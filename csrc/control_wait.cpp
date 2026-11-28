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

}

namespace flexkv {
void register_control_wait_bindings(py::module_& m) {
    m.def("wait_control_sends", &wait_control_sends);
    m.def("match_prefix_keep_gil", &match_prefix_keep_gil);
    m.def("gen_hashes_nogil", &gen_hashes_nogil);
    m.def("poll_two_fds_idle", &poll_two_fds_idle);
}
}
