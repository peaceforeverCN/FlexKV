# Using FlexKV with SGLang

[中文文档](README_zh.md)

## Version compatibility

There are two different SGLang integration paths. Choose the one that matches
your model.

> Status last checked: August 6, 2026.

| Use case | SGLang version | Patch required? |
| --- | --- | --- |
| Standard models | SGLang `v0.5.16` or later, or a recent `main` | No |
| DeepSeek V4 | SGLang PR [#31781](https://github.com/sgl-project/sglang/pull/31781), pinned to commit [`ee0465a`](https://github.com/sgl-project/sglang/commit/ee0465a09196421a6e4d53a3103eccdef1dd32ac) | No local patch; use the pinned SGLang commit |
| DeepSeek V4.1 | SGLang PR [#31781](https://github.com/sgl-project/sglang/pull/31781), pinned to the latest commit | No local patch; use the pinned SGLang commit e74b2ec897256fe50bffaa97a066e14bfc113c1f |

### Standard models: use upstream SGLang directly

The base FlexKV integration was merged into upstream SGLang by
[sglang#29701](https://github.com/sgl-project/sglang/pull/29701) and is included
in SGLang `v0.5.16` and later. Do **not** apply
`sglang_flexkv_connector.patch` to these versions.

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
git checkout v0.5.16  # or use a newer release/main
```

### DeepSeek V4: pin the unmerged SGLang adaptation

FlexKV's DeepSeek V4 support is present on FlexKV `main` (merged by
[FlexKV#225](https://github.com/taco-project/FlexKV/pull/225)), but the matching
SGLang adaptation has **not** been merged upstream yet. Until
[sglang#31781](https://github.com/sgl-project/sglang/pull/31781) is merged, fetch
the PR and pin the commit below instead of using an SGLang release or `main`
alone:

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
git fetch origin pull/31781/head
git checkout -b flexkv-dsv4 ee0465a09196421a6e4d53a3103eccdef1dd32ac
```

Use this with the current FlexKV `main` branch:

```bash
git clone https://github.com/taco-project/FlexKV.git
cd FlexKV
git checkout main
```

The PR is still under development, so check its status before updating the
pinned SGLang commit. DeepSeek V4's unified-KV layout and `--enable-hisparse`
are not supported by that commit.

### DeepSeek V4.1: pin the unmerged SGLang adaptation

FlexKV's DeepSeek V4.1 support is on FlexKV `main` (merged by
[FlexKV#303](https://github.com/taco-project/FlexKV/pull/303)), but the matching
SGLang adaptation has **not** been merged upstream yet. Until
[sglang#31781](https://github.com/sgl-project/sglang/pull/31781) is merged, do
not use an SGLang release or `main` alone. Fetch that PR and pin the commit
below:

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
git fetch origin pull/31781/head
git checkout -b flexkv-dsv4 xxxxxxxxxxx
```

The current FlexKV `main` branch is sufficient for this deployment.

## Launch

After installing SGLang and FlexKV, create a FlexKV configuration file. For
example:

```yaml
# flexkv_config.yaml
cpu_cache_gb: 16
```

Launch SGLang with the built-in FlexKV backend:

```bash
python -m sglang.launch_server \
  --model-path <model> \
  --enable-flexkv \
  --flexkv-config-file /path/to/flexkv_config.yaml \
  # ... other SGLang arguments
```

The equivalent explicit backend option is
`--radix-cache-backend flexkv`. See SGLang's
[`flexkv/README.md`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/storage/flexkv/README.md)
for detailed configuration and validation instructions.

## Integration boundary

The core FlexKV connector logic (`FlexKVComm` and `FlexKVConnector`) lives in
this directory:

| File | Description |
|------|-------------|
| `comm.py` | 3-axis (PP × CP × TP) cross-rank communication layer |
| `connector.py` | `FlexKVConnector` wrapping `KVManager` for SGLang |

SGLang's `storage/flexkv/__init__.py` dynamically loads the connector from
`flexkv.integration.sglang.connector` via `importlib`, so future FlexKV logic
changes typically only require updating the FlexKV repo.

Set `FLEXKV_ENABLE_COLLECTIVE_SYNC=0` to disable cross-rank sync
(scatter/barrier/all_reduce). In deployments without Pipeline Parallelism (PP),
disabling it reduces sync overhead and improves performance.

## About the patch in this directory

`sglang_flexkv_connector.patch` is retained only as a legacy reference for the
old pre-upstream integration. It is not required for supported SGLang releases,
and it must not be used for the DeepSeek V4 path above.

## Draft-cache adapter contract

Pair a draft-aware SGLang adapter with a connector exposing
`supports_draft_cache = True`. The adapter forwards the ordered union of
packed and sidecar device pools, deduplicating by object identity. Separate
Mamba draft state, request rings, and layer-sharded draft pools are unsupported.

Draft layers are tail layers of the target's Full KV layout: they share the
target slot ids, cache key, CPU block and remote (Mooncake) object, so every
cache tier, prefetch and restore path carries them without draft-specific code.
MLA/DSA draft rows are identical across TP ranks; MHA/GQA draft pools (e.g.
DFLASH) register separate K and V groups marked `rank_private`, which move each
rank's own stretch of the CPU block. Quantized MHA pools with block scales are
not supported yet.

The SDK retains the logical IDs of active Index-K layers. Skip-topk layers
may be empty or alias an earlier active buffer. Paged draft SWA must share
its target's mapping and page size and cover the target's physical slots.
Supported members use the existing cache entry, budget and completion path.

For single-node pipeline parallel hybrid Mamba models, the adapter sets
`pp_mamba_draft_cache=True` on all ranks and passes draft pools only on the
last stage. The connector advertises `supports_pp_mamba_draft_cache`; the tail
stage's layer range grows by the draft layer count, and the stages share a
joint cache namespace while transferring their own KV/Mamba slots. EAGLE/NextN
uses bigram keys and is limited to synchronous restore in the adapter. DFLASH
uses the target's keys and can use layerwise CPU restore for PD Prefill. On
GLM-5.3 Flash with DFlash2, single-node PP4 × TP2 and a 32 GiB CPU L2 pool
without hugepages, all four stages completed layerwise H2D after a GPU-radix
flush: 3,072 host-hit tokens, zero device-hit tokens, and the same first token
as the cold request. This used the SGLang fake decode sender; it does not
validate real Decode, cross-node KV transfer, or Mooncake Store restore.
