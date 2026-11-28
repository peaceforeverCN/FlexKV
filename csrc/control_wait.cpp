#include "control_wait.h"
#include "cache_utils.h"
#include "radix_tree.h"
#include <torch/extension.h>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <torch/csrc/utils/pybind.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <poll.h>
#include <stdexcept>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace py = pybind11;
namespace {
inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

Py_ssize_t wait_control_sends(py::list fifo, Py_ssize_t limit) {
    if (limit < 0) throw py::value_error("limit must be nonnegative");
    auto count = std::min<Py_ssize_t>(py::len(fifo), limit);
    std::vector<c10::intrusive_ptr<c10d::Work>> batch;
    for (Py_ssize_t i = 0; i < count; ++i)
        batch.push_back(fifo[i].cast<c10::intrusive_ptr<c10d::Work>>());
    Py_ssize_t consumed = 0;
    auto release = [&]() {
        if (consumed && PyList_SetSlice(fifo.ptr(), 0, consumed, nullptr))
            throw py::error_already_set();
    };
    try {
        py::gil_scoped_release unlock;
        for (auto& work : batch) { work->wait(); ++consumed; }
    } catch (...) { release(); throw; }
    release();
    return consumed;
}

std::shared_ptr<flexkv::CMatchResult> match_prefix_keep_gil(
    flexkv::CRadixTreeIndex& index, torch::Tensor& hashes, int blocks, bool update) {
    return index.match_prefix(hashes, blocks, update);
}

void gen_hashes_nogil(flexkv::Hasher& hasher, const torch::Tensor& tokens,
                      int page, torch::Tensor& hashes) {
    py::gil_scoped_release unlock;
    flexkv::gen_hashes(hasher, tokens, page, hashes);
}

bool poll_two_fds_idle(int fd0, int fd1) {
    if (fd0 < 0 || fd1 < 0) return false;
    pollfd fds[2] = {{fd0, POLLIN, 0}, {fd1, POLLIN, 0}};
    return ::poll(fds, 2, 0) == 0 && !fds[0].revents && !fds[1].revents;
}

constexpr size_t kMaxRanks = 16, kRingSlots = 1024, kRingMask = kRingSlots - 1;
constexpr uint64_t kStoppedBit = 1ULL << 63;
struct alignas(64) RankCursor { std::atomic<uint64_t> ack_seq; char pad[56]; };
struct alignas(64) RingSlot {
    std::atomic<uint64_t> seq;
    int64_t task_id, hit_length, check_tag;
    char pad[32];
};
struct alignas(64) ShmLookupRing {
    std::atomic<uint64_t> state;
    char pad[56];
    RankCursor cursors[kMaxRanks];
    RingSlot slots[kRingSlots];
};
static_assert(sizeof(RankCursor) == 64 && sizeof(RingSlot) == 64);
ShmLookupRing* ring_from_addr(uintptr_t addr) {
    if (!addr || addr % 64) throw std::runtime_error("unaligned shm lookup ring address");
    return reinterpret_cast<ShmLookupRing*>(addr);
}
void validate_seq(uint64_t seq) {
    if (!seq || seq & kStoppedBit) throw std::runtime_error("invalid shm lookup sequence");
}
std::pair<uint64_t, bool> shm_ring_state(uintptr_t addr) {
    auto st = ring_from_addr(addr)->state.load(std::memory_order_acquire);
    return {st & ~kStoppedBit, bool(st & kStoppedBit)};
}
void shm_ring_close(uintptr_t addr) {
    if (addr && !(addr % 64))
        ring_from_addr(addr)->state.fetch_or(kStoppedBit, std::memory_order_acq_rel);
}

bool shm_ring_publish(uintptr_t addr, int size, uint64_t seq, int64_t tid,
                      int64_t hit, double timeout, int64_t tag, bool stop_on_timeout) {
    validate_seq(seq);
    if (size <= 0 || size > int(kMaxRanks)) throw std::runtime_error("invalid shm world size");
    auto* ring = ring_from_addr(addr);
    auto st = ring->state.load(std::memory_order_acquire);
    if (st & kStoppedBit) throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
    if (st != seq - 1) {
        shm_ring_close(addr);
        throw std::runtime_error("FlexKV shm lookup publisher sequence desync");
    }
    if (seq > kRingSlots && size > 1) {
        py::gil_scoped_release unlock;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout);
        for (int r = 1; r < size; ++r) {
            uint64_t spins = 0;
            while (ring->cursors[r].ack_seq.load(std::memory_order_acquire) + kRingSlots < seq) {
                if (ring->state.load(std::memory_order_acquire) & kStoppedBit)
                    throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
                cpu_relax();
                if ((++spins & 4095) == 0) {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        if (!stop_on_timeout) return false;
                        shm_ring_close(addr);
                        throw std::runtime_error("FlexKV shm lookup fallback: backpressure timeout");
                    }
                    std::this_thread::yield();
                }
            }
        }
    }
    auto& slot = ring->slots[seq & kRingMask];
    slot.task_id = tid; slot.hit_length = hit; slot.check_tag = tag;
    slot.seq.store(seq, std::memory_order_release);
    uint64_t expected = seq - 1;
    if (!ring->state.compare_exchange_strong(expected, seq, std::memory_order_acq_rel)) {
        shm_ring_close(addr);
        if (expected & kStoppedBit)
            throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
        throw std::runtime_error("FlexKV shm lookup publisher sequence desync");
    }
    return true;
}

py::object shm_ring_wait(uintptr_t addr, int rank, uint64_t seq, double timeout,
                         int64_t expected_tag, bool stop_on_timeout) {
    validate_seq(seq);
    if (rank <= 0 || rank >= int(kMaxRanks)) throw std::runtime_error("invalid shm follower rank");
    auto* ring = ring_from_addr(addr);
    auto published = ring->state.load(std::memory_order_acquire);
    if ((published & ~kStoppedBit) >= seq) {
        auto& slot = ring->slots[seq & kRingMask];
        auto tid = slot.task_id, hit = slot.hit_length, tag = slot.check_tag;
        ring->cursors[rank].ack_seq.store(seq, std::memory_order_release);
        if (tag != expected_tag) {
            shm_ring_close(addr);
            throw std::runtime_error("FlexKV shm lookup rank desync: check_tag mismatch");
        }
        return py::make_tuple(tid, hit);
    }
    if (published & kStoppedBit)
        throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
    int64_t tid, hit, tag;
    bool expired = false;
    {
        py::gil_scoped_release unlock;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout);
        uint64_t hot_limit = timeout <= 0 ? 0 : std::min<uint64_t>(300000, uint64_t(timeout * 1.5e8) + 1024);
        uint64_t spins = 0;
        while (true) {
            auto st = ring->state.load(std::memory_order_acquire);
            if ((st & ~kStoppedBit) >= seq) break;
            if (st & kStoppedBit) throw std::runtime_error("FlexKV shm lookup fallback: channel closed");
            cpu_relax();
            if (++spins >= hot_limit && (spins & 255) == 0) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    if (!stop_on_timeout) { expired = true; break; }
                    auto prev = ring->state.fetch_or(kStoppedBit, std::memory_order_acq_rel);
                    if ((prev & ~kStoppedBit) >= seq) break;
                    throw std::runtime_error("FlexKV shm lookup fallback: follower timeout");
                }
                std::this_thread::yield();
            }
        }
        if (!expired) {
            auto& slot = ring->slots[seq & kRingMask];
            tid = slot.task_id; hit = slot.hit_length; tag = slot.check_tag;
            ring->cursors[rank].ack_seq.store(seq, std::memory_order_release);
        }
    }
    if (expired) return py::none();
    if (tag != expected_tag) {
        shm_ring_close(addr);
        throw std::runtime_error("FlexKV shm lookup rank desync: check_tag mismatch");
    }
    return py::make_tuple(tid, hit);
}
}

namespace flexkv {
void register_control_wait_bindings(py::module_& m) {
    m.def("wait_control_sends", &wait_control_sends);
    m.def("match_prefix_keep_gil", &match_prefix_keep_gil);
    m.def("gen_hashes_nogil", &gen_hashes_nogil);
    m.def("poll_two_fds_idle", &poll_two_fds_idle);
    m.def("shm_ring_bytes", []() { return sizeof(ShmLookupRing); });
    m.def("shm_ring_state", &shm_ring_state);
    m.def("shm_ring_close", &shm_ring_close);
    m.def("shm_ring_publish", &shm_ring_publish, py::arg("addr"), py::arg("world_size"),
          py::arg("seq"), py::arg("task_id"), py::arg("hit_length"), py::arg("timeout_s"),
          py::arg("check_tag") = 0, py::arg("stop_on_timeout") = true);
    m.def("shm_ring_wait", &shm_ring_wait, py::arg("addr"), py::arg("rank"),
          py::arg("seq"), py::arg("timeout_s"), py::arg("expected_tag") = 0,
          py::arg("stop_on_timeout") = true);
}
}
