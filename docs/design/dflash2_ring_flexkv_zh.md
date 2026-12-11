# DFlash2 物理 Ring 接入 FlexKV

## 1. 整体思路

- **Prefill 和 Decode 都保留物理 Draft KV ring。** 在 ring 接入 FlexKV 的模式下，取消固定的 2048-token 尾窗重算。Prefill 把命中的 Draft KV 搬进当前请求的 ring，只为新算的 token 生成 Draft KV；P→D 仍走 Mooncake `DRAFT_SWA_RING`。
- **继续用现有 Mamba 联合槽。** L2 仍按前缀存 `[KDA state | Draft KV 尾窗]`，draft 只存一份。区分 Target 页表和 Draft ring 页表：Target/Indexer/KDA 走原流程，draft 按请求的 ring 页号搬运。不新增缓存树、L3 key 或 copy kernel。
- **按命中情况决定搬什么。** L2 命中更深的 Mamba checkpoint：补缺失的 Target/Indexer，恢复 KDA 和所需 draft。L1、L2 命中同一 checkpoint：保留 L1 的 Target/Indexer/KDA，只搬 L2 draft。只有 L1 命中且 draft 有缺口：不重算、不发起 FlexKV 拷贝。现有 PD 会发送完整的可见页，且 ring row 没有可验证的跨请求归属；因此仅在 Prefill 初始化可能随 PD 发出的缺口和末页填充区域，避免传出上一请求的数据。这些字节不算命中或有效 draft，也不写回 L2/L3。

## 2. 实现拆分与估算

| 模块 | 怎么改 | 实现行数 |
|---|---|---:|
| SGLang：模式接线 | 仅在 ring + 联合槽模式下注册 Prefill 尾 stage 的 draft pool、关闭固定 Draft Prefix-Trim；保留原有 Mooncake 传输和其他模式。 | 50–80 |
| SGLang：ring 映射与生命周期 | 复用已有 ring 页号计算。分配请求 row 后绑定 H2D 地址，恢复完成后才写同页的新 token；D2H 完成前不释放或覆写源 row。 | 100–160 |
| SGLang：L1 命中、L2 未命中 | 直接继续调度，不做 FlexKV 拷贝或重算；只做第一章的 PD 安全初始化。若本次新算的 token 没覆盖完整尾窗，则跳过联合槽写回。 | 30–50 |
| FlexKV：注册和页号绑定 | 允许 ring 作为联合槽的独立 Draft KV 池，复用 `mamba_draft_pages` 绑定 GPU 页号。恢复范围按 draft 尾窗计算，不按 L1 的 Target 命中边界裁掉。 | 60–100 |
| FlexKV：同边界只搬 draft | 没有 Full 缺页时也能查到并 pin 住 L2 联合槽；复用末 PP stage 已有的整次完成 worker 和 Mamba H2D，不搬 Full/Indexer/KDA，不增加 L2 Target 命中计数。普通联合恢复仍走 layerwise。 | 80–140 |
| **合计** | **SGLang 180–290 行；FlexKV 140–240 行。保留异步 PUT、PP/CP2 和 layerwise 路径。** | **320–530** |

行数为新增或实质修改的非空实现行，不含测试和文档。

## 3. 注意点

1. **只改 Prefill 的缓存接入，不改物理 ring、PD 传输或 Decode。** L1 保留原有按请求分配的物理 Draft KV ring。匹配后复用缓存，只为新算的 token 生成 Draft KV，不再固定重算 2048 tokens。Mooncake `DRAFT_SWA_RING` 的传输和 Decode 侧逻辑保持不变。
2. **复用 Mamba 联合槽和现有 copy 路径，重点校验 draft 页地址。** 写入和恢复都按同一 checkpoint 的逻辑尾窗顺序，将联合槽内页序号映射到当前请求的 ring 物理页；不能拿 Target 页号代替，尤其要核对跨页和回绕。同边界只搬 draft；更深命中继续用 layerwise 搬缺失的 Full/Indexer、KDA 和 draft。仅 L1 命中且尾窗不完整时，不做 FlexKV 拷贝、重算或写回。
3. **PP4 CP2、L2 单份布局和 L3 连通性是验收项。** 单机 8 卡 PP4 CP2（`tp_size=2`，实际 attention TP=1）下验证只有末 PP stage 搬 draft。L2 每个 Full/Indexer 逻辑页只存一份；每个 Mamba 联合槽只存一份完整 KDA（保留两个不同的 CP rank 分片）和一份 draft，不因 CP2 或 ring 新增副本或预留。L3 继续用现有 `FlexKV_mamba` 单 key 整槽读写；预期不改布局和协议，但要验证实际写入、读回及恢复到 ring。
