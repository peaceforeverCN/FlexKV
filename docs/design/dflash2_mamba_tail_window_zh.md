# DFlash2 draft 尾窗放进现有 Mamba slot

## 原则

1. **和 Mamba 同池，只新增一个槽布局：`[KDA state | draft 尾窗]`。** 沿用现有 slot ID、匹配、分配、pin、LRU、淘汰、发布和回收流程；L1 照常复用。只调整数据面的槽布局、计费、页映射和 copy，不新增 draft 任务、命中旗标、逐页检查或 GPU 暂存。两部分都写完才发布。池预算仍用 `cpu_mamba_cache_ratio`，按联合槽完整大小计费。
2. **L3 沿用现有 `FlexKV_mamba` 单 key 整槽同步。** 不加 draft key，不改读写和预取流程；只校验新旧版式隔离、对象字节数和预取计费，补齐短前缀空位清零。
3. **每个联合槽只存一份 draft。** 不为不同 TP rank 或 CP rank 另存副本，也不设计第二种 TP 存储方案。GPU 上沿用现有 draft buffer 和各 rank 的布局；写入和恢复按实际逻辑页映射到同一份 L2 尾窗。

## 方案

命中该布局的 Mamba checkpoint 就代表对应尾窗可用；KDA state 和 draft 同槽发布、同槽回收。

- **存多少：**当前 PP4 × TP2 的 GLM DFlash2 BF16 Prefill 在 Full 布局中已实现两个 TP rank 在 L2 **共存一份 draft K/V**。启用 Mamba 联合槽后，draft 不再随 Full 写入，只在联合槽内保存一份尾窗。窗口从模型配置读取：2048 token，256 token/页时固定预留 8 页；短前缀只写实际有的页。每页含 5 层 K/V，共 **5 MiB/页**，因此联合槽的 draft 增量是 **40 MiB/槽**，不含 KDA state。预算仍用 `cpu_mamba_cache_ratio`，按联合槽完整大小计费。
- **单份存储：**当前 CP1 路径沿用 SGLang 的 `tp_replicated_draft_kv` 标记和 FlexKV 的 `sharded` copy：末 PP stage 的两个 TP rank 各持有完整 GPU draft K/V，写 L2 时各写一半，恢复时各读完整一份。CP2 也必须落到同一份 CPU 尾窗布局，但不能直接假定两个 rank 的 GPU 页号或内容相同；按逻辑页验证归属、合并与恢复后才启用。
- **写入 L2：控制面沿用现有 Mamba PUT，只改数据面。** 在 Full 去重裁页前从完整 GPU 页表保留 draft 尾窗映射；即使 Full 写入映射为空，也不能丢掉 draft 源页。Full 只写未命中的目标 KV 页。**Full 全命中但 Mamba 未命中，照常用本次 checkpoint 的 GPU 数据写联合槽**；Mamba 已命中则整槽复用。state 和 draft 纳入现有任务的完成条件，全部写完才由原流程发布。
- **恢复到 GPU：**KDA state 回现有 GPU Mamba slot；从同一份 L2 draft 尾窗直接写回各 rank 的**对应逻辑页的 draft K/V buffer**，页号取自请求的目标 Full 页表。目标 Full KV 恢复范围不变。若 L1 已命中更短的有效 checkpoint，重叠页沿用 L1，只往需要恢复的 GPU 页补剩余尾窗。draft 读取只用当前窗口。
- **L1 沿用原匹配、发布和复用：**L2 恢复只恢复该 checkpoint 的 draft 尾窗。较早的分叉处若只有 Full KV，现有匹配仍从更早的有效 Mamba 边界继续算。重新计算后若发布新 checkpoint，radix 去重可能保留原 Full 页、释放带着新 draft 的重复页。尾 stage 在释放前仅把新尾窗中重叠的 draft 页搬到原槽位，跳过 L1 已复用的前缀和在途 PUT 正读的有效页；不覆盖目标 KV，不加页标记，不改匹配或淘汰。
- **PP / L3：**只有尾 PP stage 搬 draft，沿用已有传输任务和完成通知。L3 沿用一个 `FlexKV_mamba` key 整槽读写、先预取到 L2；对象中也只有一份 draft 尾窗。短前缀的空位写盘前清零。新布局从空 L1/L2 启动，L3 不读旧版式。未启用联合槽时仍走现有 Full-draft 路径；EAGLE/NextN 和 paged SWA 不变。首版不做真实 P→D 或 GPU 缩池。

## 最小改动与估算

按新增或实质改写的非空行计，不含文档、部署或环境修复，不重算已实现的 Full TP 共享。下表是 **PP4 × CP1 × TP2 联合槽基线**的原始估算；实际 L1 需要在去重前保留 draft 字节，但不改重绑规则或原生 `RegionBatch` 寻址。**CP2 是交付目标，不包含在基线行数内**；现有门禁、页归属和跨 rank 映射核实后再单列增量，不能把基线估算当成完整交付估算。

| 模块 | 最小改法 | 实现行 | 测试行 | 主要验证点 |
|---|---|---:|---:|---|
| SGLang 启用与门禁 | 传递 draft 实际读取窗口，校验所有层均可只读尾窗；沿用当前 DFlash2 GPU buffer，其他配置走原路径。 | 30–60 | 20–40 | 2048 token、旧路径不变、真实 P→D 不误入 |
| FlexKV 布局注册与计费 | draft 从 Full 挪入 Mamba；KDA state 维持原布局，draft 只计一份；核对主进程和传输进程使用相同槽大小。 | 70–120 | 30–55 | Full 不再计入 draft、全 PP 联合槽只增加 40 MiB、容量按完整槽计费 |
| FlexKV PUT/GET | 保留 Full 裁页前的尾窗源页；按恢复终点与 L1 重叠选目标页；把 draft copy 纳入原完成和失败流程。 | 70–130 | 45–80 | Full 全命中仍能写槽、冷读回一致、失败不发布 |
| 页映射、PP 与 layerwise | 在原传输参数中分别绑定 state 槽号、draft 页号和 CPU 槽内偏移；只在尾 stage 搬 draft，沿用已有完成通知。 | 140–240 | 70–125 | 页号与偏移、完成顺序、L1 分叉及去重重绑回归 |
| Mooncake L3 与预取 | 保留单 key 整槽 I/O 和预取；补实际 key 的版式与 draft 权重隔离、短前缀空位清零，并核对现有 `snapshot_bytes` 计费。 | 25–50 | 25–45 | 单对象存一份、旧 key 不串读、空位清零、预算正确 |
| **CP1 基线合计** | **其中 L2：310–550 实现行 / 165–300 测试行** | **335–600** | **190–345** | **两仓合计 525–945 行，不含 CP2 增量** |

## GPU 验收范围

- **CP2 优先：**上层兼容现有 DFlash2 Prefill 和 GPU KV buffer。重点用 `pp_size=4`、`attn_cp_size=2`、`tp_size=2` 跑真实 GPU；`PP4 × CP1 × TP2` 只作对照，不替代 CP2 验收。这里 CP 指 Prefill attention CP；在 attention DP 为 1 时，这组参数的 attention TP 为 1，不是额外乘以 2 的 attention TP。
- **任务 A 启用方式：**支持滑窗尾部恢复的单机 `PP4 × CP1 × TP2` GLM DFlash2 BF16 Prefill 配置在 `sharded` 模式下默认启用联合槽，无需设置环境变量。不适用的配置保留原布局；显式设置 `FLEXKV_MAMBA_DRAFT_TAIL=0` 也保留原布局（draft 随 Full 存，Mamba 槽只存 state）。显式设置 `FLEXKV_MAMBA_DRAFT_TAIL=1` 时，不兼容的布局或非 `sharded` 模式会报错。用空 L1/L2 切换布局，不用于真实 P→D。原 SGLang CP2 门禁未改；同一槽布局可作为任务 B 的基础，但 CP2 的页归属及恢复仍需单独验证。
- **先 L2 后 L3：**重点测 CP2 下 8 页窗口及短前缀的 rank 页映射、单份槽内各写入区间无重叠且覆盖有效尾窗、各 rank 恢复字节和同配置的冷算基准一致、只有尾 PP stage 搬 draft。覆盖 Full 全命中/Mamba 未命中、layerwise 完成和失败、L1/L2 拼窗。L1 照常入树、复用和延伸；验证较早分叉新挂 checkpoint 后，radix 去重重绑保留的页仍有完整尾窗。最后验证 L3 单 key 整槽、短前缀清零及先预取到 L2 后恢复。

## 任务拆分

- **任务 A：实现联合槽，不处理 CP2。** 按本文方案实现并验证 `PP4 × CP1 × TP2` 基线，包括 Mamba 同池单份 draft 尾窗、L2 PUT/GET、PP layerwise 和 L3 单 key 同步，保留现有 L1 复用。A 的实现和验收不依赖 CP2，行数按上表基线估算。
- **任务 B：实现 PP4 × CP2 并行。** 在 A 的联合槽基础上适配 `pp_size=4`、`attn_cp_size=2`、`tp_size=2`，仍只存一份 draft，不新增存储方案。B 负责 CP2 的上层接入、页映射和真实 GPU 验收；改动量单独估算。
