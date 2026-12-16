#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <xxhash.h>

#include <torch/extension.h>

#include "cache_utils.h"

namespace flexkv {

int get_hash_size() { return sizeof(HashType); }

Hash128 digest_hash128(const void *data, size_t size) {
  const auto digest = XXH3_128bits(data, size);
  return {digest.low64, digest.high64};
}

// Specify little-endian bytes explicitly: sizeof/layout of a C++ struct is
// not part of the chained hash protocol. This matches B !44 on x86_64.
static void write_le(uint8_t *dst, uint64_t word, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    dst[i] = static_cast<uint8_t>(word);
    word >>= 8;
  }
}

void gen_hashes128(const int64_t *tokens, size_t num_blocks,
                   size_t tokens_per_block, const Hash128 *anchor,
                   uint64_t *out_words) {
  if (num_blocks == 0) {
    return;
  }
  // Keep the usual page sizes on the stack, including the int64 fallback.
  std::array<uint8_t, 17 + 1024 * sizeof(int64_t)> local;
  std::vector<uint8_t> heap;
  uint8_t *data = local.data();
  if (tokens_per_block > 1024) {
    heap.resize(17 + tokens_per_block * sizeof(int64_t));
    data = heap.data();
  }
  Hash128 prior = anchor ? *anchor : Hash128();
  bool has_prior = anchor != nullptr;
  for (size_t b = 0; b < num_blocks; ++b, tokens += tokens_per_block) {
    size_t prefix_size = 0;
    if (has_prior) {
      write_le(data, prior.lo, 8);
      write_le(data + 8, prior.hi, 8);
      prefix_size = 16;
    }
    uint8_t *payload = data + prefix_size;
    size_t i = 0;
    for (; i < tokens_per_block; ++i) {
      const auto token = static_cast<uint64_t>(tokens[i]);
      if (token > UINT32_MAX) {
        break;
      }
      write_le(payload + i * 4, token, 4);
    }
    size_t payload_size = tokens_per_block * 4;
    if (i != tokens_per_block) {
      // A negative or >uint32 token selects the tagged int64 encoding.
      payload[0] = 0xff;
      for (i = 0; i < tokens_per_block; ++i) {
        write_le(payload + 1 + i * 8, static_cast<uint64_t>(tokens[i]), 8);
      }
      payload_size = 1 + tokens_per_block * 8;
    }
    prior = digest_hash128(data, prefix_size + payload_size);
    out_words[2 * b] = prior.lo;
    out_words[2 * b + 1] = prior.hi;
    has_prior = true;
  }
}

Hasher::Hasher() {
  xxhasher = XXH64_createState();
  if (xxhasher == nullptr) {
    throw std::runtime_error("Failed to create XXH64 state");
  }
  reset();
}

Hasher::~Hasher() {
  if (xxhasher != nullptr) {
    XXH64_freeState(xxhasher);
  }
}

void Hasher::reset() { XXH64_reset(xxhasher, 0); }

HashType Hasher::digest() { return XXH64_digest(xxhasher); }

Hasher &Hasher::update(const torch::Tensor &input) {
  assert(input.ndim() == 1);
  XXH64_update(xxhasher, input.data_ptr(),
               input.numel() * input.element_size());
  return *this;
}

Hasher &Hasher::update(const void *input, size_t size) {
  XXH64_update(xxhasher, input, size);
  return *this;
}

void gen_hashes(Hasher &hasher, const torch::Tensor &token_ids,
                int tokens_per_block, torch::Tensor &block_hashes) {
  TORCH_CHECK(tokens_per_block > 0, "tokens_per_block must be positive");
  TORCH_CHECK(token_ids.dim() == 1 && token_ids.device().is_cpu() &&
                  token_ids.is_contiguous() && token_ids.scalar_type() == torch::kInt64,
              "legacy block hash tokens must be a contiguous CPU int64 vector");
  TORCH_CHECK(block_hashes.dim() == 1 && block_hashes.device().is_cpu() &&
                  block_hashes.is_contiguous() &&
                  (block_hashes.scalar_type() == torch::kInt64 ||
                   block_hashes.scalar_type() == torch::kUInt64) &&
                  token_ids.numel() / tokens_per_block == block_hashes.numel(),
              "legacy 64-bit block hashes require one contiguous CPU 64-bit word per block");

  int num_blocks = block_hashes.numel();
  int64_t *token_ids_ptr = token_ids.data_ptr<int64_t>();
  HashType *block_hashes_ptr =
      reinterpret_cast<HashType *>(block_hashes.data_ptr());

  for (int i = 0; i < num_blocks; i++) {
    hasher.update(token_ids_ptr + i * tokens_per_block,
                  tokens_per_block * sizeof(int64_t));
    block_hashes_ptr[i] = hasher.digest();
  }
}

} // namespace flexkv
