#pragma once

#include <cstdint>

#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include <xxhash.h>
namespace py = pybind11;

namespace flexkv {

// Legacy XXH64 remains the default 8-byte ABI and native radix key type.
using HashType = XXH64_hash_t;

struct Hash128 {
  uint64_t lo = 0;
  uint64_t hi = 0;
};

int get_hash_size();
Hash128 digest_hash128(const void *data, size_t size);
void gen_hashes128(const int64_t *tokens, size_t num_blocks,
                   size_t tokens_per_block, const Hash128 *anchor,
                   uint64_t *out_words);

class Hasher {
private:
  XXH64_state_t *xxhasher;

public:
  Hasher();
  ~Hasher();
  void reset();
  Hasher &update(const torch::Tensor &input);
  Hasher &update(const void *input, size_t size);
  HashType digest();
};

void gen_hashes(Hasher &hasher, const torch::Tensor &token_ids,
                int tokens_per_block, torch::Tensor &block_hashes);

} // namespace flexkv
