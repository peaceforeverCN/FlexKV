# DFlash2 draft 尾窗放进现有 Mamba slot

## 方案

**不新建缓存。把 DFlash2 draft 当成现有 Mamba slot 的一个额外 layout：`[KDA state | draft 尾窗]`。** CPU 上共用现有 Mamba slot ID、分配、pin、LRU、驱逐和读写完成流程。**只要该布局的 Mamba checkpoint 命中，draft 就在**：state 和 draft 写完才发布，同一槽一起回收。不加 draft 存在性检查、命中旗标、独立 key、pool、LRU 或 GPU 暂存 buffer。

- **存多少：**从当前 DFlash2 模型配置读取 2048 token。Mamba checkpoint 按页对齐，256 token/页时固定预留 8 页，保存同一边界前最近的 8 页；短前缀只存实际有的页。每页含 5 层的 K/V，单份为 **5 MiB/页**。PP4 × TP2 Prefill 的旧 Full 布局按 rank 各存一份，8 页折算为 **80 MiB**；修复后的 Full 布局只存一份，8 页折算为 **40 MiB**，也是拟议联合槽的 draft 增量，两者均不含 KDA state。预算仍用 `cpu_mamba_cache_ratio`，按实际联合槽字节计费。
- **TP 共享前提：**GLM DFlash2 BF16 Prefill 的末 PP stage 在两个 TP rank 上都用完整 draft 权重、相同的 target 特征和位置生成 K/V，不按 head 切分。只有 SGLang 明确标记为 TP 副本的组才用单份布局和 `sharded`；其他组保留原布局。真实 PP4 × TP2 请求仍需抽查对应逻辑页的逐字节一致性。
- **写入 L2：**在 Full 去重裁页前，从完整页表取尾窗。Full 仍只写未命中页。共享 draft 页由两个 rank 各写一半，拼成槽内一份完整的 K/V；state 和所有 draft 分片写完才发布。**Full 全命中但 Mamba 未命中，也照常写联合槽**；Mamba 已命中则整个槽复用。
- **恢复到 GPU：**KDA state 回现有 GPU Mamba slot；两个 TP rank 各从同一份 L2 draft 数据恢复完整 K/V，直接写到**对应逻辑页的 draft K/V buffer**，页号取自该请求目标 Full 页表。目标 Full KV 恢复范围不变。若 L1 已命中更短的有效 checkpoint，重叠页沿用 L1，只往新分配的页补剩余尾窗。draft 读取只用当前窗口。
- **L1 首版：**没有从 L2 稀疏恢复过的请求继续沿用原有 L1 发布和 PUT；此时入树的 Full 页仍带对应的 draft。**从 L2 只恢复尾窗的请求继续用自己的页，首版不再把它发布到 L1，也不为它后续增长的前缀写新 checkpoint。** 这是按请求路径固定分流，不逐页判断 draft、不改 radix 去重和 LRU、不做 GPU 到 GPU 补拷贝。原有 L1 checkpoint 和这次命中的 L2 槽都不受影响；请求完成仍走原释放流程。
- **PP / L3：**只有尾 PP stage 搬 draft，沿用已有传输任务和完成通知。L3 沿用一个 `FlexKV_mamba` key 整槽读写、先预取到 L2；短前缀的空位写盘前清零。新布局从空 L1/L2 启动，L3 不读旧版式。旧 Full-draft、EAGLE/NextN 和 paged SWA 路径保留；首版不做真实 P→D 或 GPU 缩池。

## 最小改动与估算

估算单位是**新增或实质改写的非空行**，不按删除量抵扣，不含本文、部署脚本或环境修复。表内按主要责任切分，无重复计数；测试行是独立增量估算。估算沿用联合槽方案的原口径，不含独立的 TP 副本核验和去重改动。

| 模块 | 最小改法 | 实现行 | 测试行 | 主要验证点 |
|---|---|---:|---:|---|
| SGLang 启用与范围门禁 | 在 `flexkv_hybrid_radix_cache.py` 的 DFlash2 分支启用新布局，传模型窗口，使用已有尾窗读取路径；旧模式默认不变。 | 20–40 | 15–25 | 2048 token、旧路径不变、真实 P→D 不误入 |
| SGLang L1 与请求释放 | 在 `flexkv_hybrid_radix_cache.py` 对新模式的 L2 恢复请求复用不入树和释放路径；不改 canonical 重绑，不加逐页检查。 | 25–50 | 30–50 | 纯 L1、L1/L2 拼窗、稀疏恢复不入树、只释放一次 |
| FlexKV 布局注册 / 计费 | 在 `draft_cache.py` / `connector.py` 把 draft K/V 组从 Full 挪到 Mamba；现有 `snapshot_bytes` 按联合布局算，共享组只计一份。 | 45–75 | 25–40 | 固定 8 页、短前缀、共享组只分配一份、槽字节数一致 |
| FlexKV PUT/GET | 在 `connector.py` / `mamba_cache_engine.py` 计算尾页切片，接入现有 Mamba PUT/GET；沿用原完成回调，不新增事务。 | 45–75 | 35–60 | Full 全命中仍能写槽、冷读回一致、失败不发布 |
| FlexKV 页映射 / PP / layerwise | 在 `kvtask.py` 和现有传输参数中带尾 stage 的页号；`RegionBatch` 用 CPU 槽内页位置和 GPU 页号直接搬，沿用已有 layerwise 通知。 | 100–160 | 50–80 | 只有尾 stage 搬 draft、页位置正确、完成后才可用 |
| FlexKV Mooncake L3 / prefetch | 使用已有 Mamba 整槽传输和预取；用实际远端 key 的版式版本隔离新旧及不同 draft 权重，预取按新槽字节计费。 | 20–40 | 25–45 | 单 key 整槽、旧 key 不串读、预取预算正确 |
| **合计** | | **255–440** | **180–300** | **两仓合计 435–740 行** |

**先做 L2，再接 L3。** L2 优先验证两件事：两个 rank 写入的分片不重叠且拼成一份完整尾窗，两卡恢复后的最后 8 页各自与旧 Full 路径逐字节一致；Full 全命中、Mamba 未命中时仍能写出完整联合槽。再验证 PP layerwise 和 L1/L2 混合命中。本方案的 Mamba 联合槽尚未落地；已实现的是现有 Full 布局的 TP 副本去重。
