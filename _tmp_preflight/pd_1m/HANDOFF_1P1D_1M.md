# DeepSeek-V4.1-Flash W4A8 Ascend A3 1P1D（1M / 1K, 99% 命中）调优归档与交接文档

- **归档时间**：2026-12-09
- **代码分支**：`exp/dsv41-fused-gmm`（remote `origin = git@github.com:kabigoon/sglang.git`）
- **基座与核心代码改动**（已在 `exp/dsv41-fused-gmm` 中生效）：
  1. `c2288b391b` — `python/sglang/srt/layers/engram.py`：`_e8m0_to_float` 256-entry FP32 LUT（`921–967×` 加速，消除 AI_CPU LeftShift）+ `_owned_rows` 稀疏归属行查找（`20–23×` 加速），实测 Bit-Exact。
  2. `0456ee704d` — `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py`：Ascend A3 DeepSeek-V4.1（`win` + `c1/c2`）Prefill CP 完整支持（通用 `strategy.local_q_indices`，同时兼容 `zigzag` 与 `interleave`），实测 16K/30K 精度 `EXACT`。
  3. 参考上游官方指南 PR：`https://github.com/sgl-project/sglang/pull/54661`（Ascend A3/A5 DeepSeek-V4.1 Mooncake PD + HiCache 指南）。

---

## 1. 任务目标与硬约束

| 维度 | 目标 / 约束 |
|---|---|
| **模型** | `DeepSeek-V4.1-Flash-1017-w4a8`（路径 `/home/weights/DeepSeek-V4.1-Flash-1017-w4a8`，自带 DSPARK draft 权重） |
| **部署形态** | **1P1D**（双机 Ascend A3，每台 8 卡 / 16 die × 64 GB HBM + 2.0 TB RAM） |
| **节点分工** | **Prefill + Router + Client**：`61.47.19.66`；**Decode**：`61.47.19.67` |
| **压测场景** | **`1M / 1K`**（`990,000` 共享前缀 + `10,000` 独立后缀 → `1,024` 输出），**`99%` 单前缀命中**（`--prefix_num 1`，等价于 `generated-shared-prefix --gsp-num-groups 1 --tokenize-prompt`） |
| **投机要求** | **必须开启 DSPARK** |
| **硬 SLA（Mean 口径）** | **`Mean TTFT < 30s`** 且 **`Mean TPOT <= 20ms`** |
| **优化目标** | 在满足上述双 SLA 前提下，最大化整机吞吐（Output tok/s & QPS / Input tok/s） |

---

## 2. 环境与硬件现状（两台机已全部核实）

- **两台 A3 机器**：`61.47.19.66` & `61.47.19.67`，CANN 9.2.0，`torch 2.13.0` + `torch_npu 2.13.0`，均 2.0 TB RAM，跨机互通正常。
- **关键定制算子（两台均已装好并实测 `bench_sli.py` 通过）**：
  1. `SparseLightningIndexer` bitmask 修复（`S=22528` 从 175ms 降到 13ms）；
  2. W4A8 融合 `grouped_matmul_swiglu_quant`（`sgl-kernel-npu#1120`，`SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1`）；
  3. `mhc_pre_sinkhorn_v2` & `mhc_post_dpskv4`。
- **PD 组件（两台均就绪）**：
  - `/usr/local/bin/sgl-router`（新版 CLI：`--model-id <id> --no-tokenizer --worker-urls http://<P> http://<D>`）；
  - `mooncake` & `memfabric_hybrid`（走 P2P `device_sdma`，纯 L1 HBM 场景下**无需**起 `mooncake_master`）。
- **两台机代码目录**：`/home/a00821909/sglang`（editable install），分支 `exp/dsv41-fused-gmm`。

---

## 3. 归档脚本清单（全部位于 `_tmp_preflight/pd_1m/`）

| 脚本 | 角色 / 运行节点 | 核心能力与关键默认配置 |
|---|---|---|
| `_tmp_preflight/pd_1m/launch_prefill.sh` | Prefill 节点（`61.47.19.66:30001`, bootstrap `8998`） | `PP=1, TP=16, DP=1, CP=16 (interleave)`, `MOE_BACKEND=ascend_ops`, `CHUNK=16384`, `MAX_RUNNING_REQUESTS=16`, `SWA_PREFIX_TAILS=2`, `MEM_FRACTION=0.92`, `MAX_TOTAL_TOKENS=0`（实测 `full_token=3.02M`）, `DSPARK(block=5, modelslim)`, MemFabric `device_sdma` |
| `_tmp_preflight/pd_1m/launch_decode.sh` | Decode 节点（`61.47.19.67:8000`） | `PP=1, TP=16, DP=16 (attn_tp=1)`, `MOE_BACKEND=deepep (low_latency)`, `HCCL_BUFFSIZE=200`, `DEEPEP_HCCL_BUFFSIZE=576`, `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64`, `MEM_FRACTION=0.88`, `MAX_TOTAL_TOKENS=1500000`, `DECODE_BS="1 2 3 4"`, `GRAPH_MAX_SEQ=1052672`, `DSPARK(block=5, modelslim)`, `DECODE_RADIX_CACHE=0` |
| `_tmp_preflight/pd_1m/run_router_and_smoke.sh` | Router & 压测调度（`61.47.19.66`, router `:30000`） | 严格等 P & D 均 `/health == 200` 后拉起 `sgl-router`，支持 `MODE=router \| smoke16k \| smoke1m \| bench1m`，自动保留完整原始客户端输出 + P/D 两端 `/metrics` 前后快照 |
| `_tmp_preflight/pd_1m/launch_unified_1m_probe.sh` | 单机 Unified 1M 预演脚本（可选排障用） | 单机 16-die 跑 Unified W4A8 + DSPARK + 1M Graph，已适配 `DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=1024` + `DEEPEP_HCCL_BUFFSIZE=640` |

### 一键启动标准命令（两台机先 `git pull origin exp/dsv41-fused-gmm`）
```bash
# 1) 61.47.19.66 (Prefill):
nohup bash _tmp_preflight/pd_1m/launch_prefill.sh > /tmp/pd1m_prefill.log 2>&1 &

# 2) 61.47.19.67 (Decode):
nohup bash _tmp_preflight/pd_1m/launch_decode.sh > /tmp/pd1m_decode.log 2>&1 &

# 3) 61.47.19.66 (Router + 冒烟 / 压测; 重启 P 或 D 后加 RESTART_ROUTER=1):
RESTART_ROUTER=1 MODE=smoke16k bash _tmp_preflight/pd_1m/run_router_and_smoke.sh
MODE=smoke1m bash _tmp_preflight/pd_1m/run_router_and_smoke.sh
MODE=bench1m D_DP=16 CONC_LIST="4 8 16" REQ_MULT=1 bash _tmp_preflight/pd_1m/run_router_and_smoke.sh
```

---

## 4. 已验证的实测硬成果【数】

### 4.1 精确 KV 显存账本（实测远优于预期！）
- `DSV4 memory calculation` 实测：**`bytes_per_full_token = 3,200.00 B`**（即 **1M tokens 完整 KV+Indexer 仅占 `~2.98 GiB`**！）。
- **Prefill (`DP=1, CP=16`, `MEM_FRACTION=0.92`)**：`available_bytes = 11.16 GB`, `swa_fixed = 2.14 GB` ⇒ **`full_token = 3,025,664`**（整机装 3.02M tokens）。
- **Decode (`DP=8`, `MEM_FRACTION=0.88`)**：`available_bytes = 9.20 GB`, `swa_fixed = 0.91 GB` ⇒ **`full_token = 2,777,984`**（每 DP rank 可独立装 2–3 条完整 1M 请求）；捕获 `bs=[1,2,3,4,6,8]` + draft verify 图后仍余 `2.68–3.02 GB`。

### 4.2 1P1D 端到端实测基线（配对 A：`P: DP1×CP16` ↔ `D: DP16, DSPARK block=5`）
| 阶段 | 场景 | 并发 C | 实测命中率 | Mean TTFT | Mean TPOT | Accept Len | 原始日志路径（`.66`） |
|---|---|---:|---:|---:|---:|---:|---|
| **Phase 1A** | `16K / 64`, 99% | 1 (N=2) | 首冷+次 99.2% | `3,742 ms` (含建链) | **`11.32 ms`** | — | `/tmp/pd1m_eval_*/smoke16k_cold_and_warm_C1.txt` |
| **Phase 1A** | `16K / 64`, 99% | 4 (N=8) | **`99.20%`** | `7,486 ms` (含多 rank 首建链) | **`12.10 ms`** | — | `/tmp/pd1m_eval_*/smoke16k_hot_C4.txt` |
| **Phase 1B** | **`1M / 1K`, 0% 冷启动** | 1 (N=1) | 0% | `97.26 s` (`97,265 ms`) | **`21.85 ms`** | — | `/tmp/pd1m_eval_1209_070429/smoke1m_cold_C1.txt` |
| **Phase 1B** | **`1M / 1K`, 99% 热命中** | 1 (N=2) | **`~99.9%`** (`Δcached=1.999M/2M`) | **`3.70 s` (`3,697 ms`)** ✅ | **`21.69 ms`** ⚠️ | **`5.14`** (上限 6.0) | `/tmp/pd1m_eval_1209_070429/smoke1m_warm_C1.txt` |

> **关键分析【推】**：
> - **`Mean TTFT = 3.70s` 远优于 `< 30s` SLA（8.1× 余量）**；
> - **`Mean TPOT = 21.69ms` 仅距 `<= 20ms` 红线差 `1.69ms`！**
> - 单步物理耗时 = `21.69 × 5.14 = 111.5 ms`（16K 时约 `~58 ms`，从 16K 到 1M 多出的 `+53.5 ms` 就是 1M 上下文下 `attn_tp=1` 单 die 独自扫描 1M Index-K + SparseFlashMla 的耗时）。

---

## 5. 已踩平的 8 条 A3 + DSV4.1 1P1D 铁律（务必牢记，勿重复踩坑！）

1. **W4A8 模型必须设 `SGLANG_DSV4_FP4_EXPERTS=True` + `--json-model-override-args '{"quantization_config": null}'` + `--language-model-only`**（不能照抄旧 W8A8 脚本的 `SGLANG_DSV4_FP4_EXPERTS=False` 或 `--quantization modelslim`）。
2. **NPU 上 DSPARK draft 必须显式传 `--speculative-draft-model-quantization modelslim`**（见 `python/sglang/srt/models/utils.py:50-55`），否则会悄悄退回 BF16 未量化加载、白吃数 GB HBM；同时必须设 **`SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0`**（A3 无 NVLink）。
3. **DSV4.1 + DSPARK + PD 两端 `attn_tp_size` 必须相等**（`python/sglang/srt/disaggregation/common/conn.py:1788-1801`）：
   - **配对 A**：P(`DP=1, CP=16 -> attn_tp=1`) ↔ D(`DP=16 -> attn_tp=1`)
   - **配对 B**：P(`DP=8, USE_CP=0 -> attn_tp=2`) ↔ D(`DP=8 -> attn_tp=2`)
4. **DSV4.1 + DSPARK + PD Prefill CP 必须用 `--cp-strategy interleave`**（`python/sglang/srt/arg_groups/deepseek_v4_hook.py:418-422`），不能用 `zigzag`。
5. **Prefill `DP=1` 必须压低 `--max-running-requests`（如 16）和 `--swa-prefix-tails`（如 2）**，否则默认 256 会把 SWA 预留池算成 `25.99 GB` 直接启动报错。
6. **HCCL / DeepEP 缓冲精确公式（必须分开调！）**：
   - 普通通信域设 **`HCCL_BUFFSIZE=200`**（640 MB 会在图捕获时 `EL0019` 爆显存）；
   - DeepEP 专用 **`DEEPEP_HCCL_BUFFSIZE`**：`LowLatencyDispatchV2` 需 `~4.25 MB × maxBs`，**`LowLatencyCombineV2` 需 `8 MB × maxBs`**（`maxBs=64` 需 `512 MB` → 设 `576 MB`）；若走 `CamMoeDispatchNormal`（`per_round=1024`）需 `579 MB` → 设 `640 MB`。
7. **`sgl-router` 铁律**：必须等 P & D **均通过 `/health == 200`** 再起 `sgl-router`（否则 5s 内省超时会被误判为 `Plain`，之后所有请求报错）；重启任一端后必须带 `RESTART_ROUTER=1` 重启 router。
8. **`--disaggregation-decode-enable-radix-cache` 当前源码门禁**：`python/sglang/srt/mem_cache/kv_cache_builder.py:401-408` 要求 `_unified_kv=True`（`unified_kv_triton`），但 `deepseek_v4_hook.py:396` 禁止 DSV4.1 使用 `unified_kv_triton`，因此 D 端默认 `DECODE_RADIX_CACHE=0`。注意：DSV4.1 本身**没有 C128 sidecar**，且 `dsv4_allocator.py:492` 已实现 `alloc_extend_swa_tail`，**后续若需要突破每 rank 2–3 条 1M 并发显存上限或压缩 P→D 传输，评估解锁 NPU DSV4.1 Decode Radix Cache 是极高价值的源码级杠杆！**

---

## 6. 当前进度与下一阶段推荐路线图

- **当前位置**：Phase 1（1P1D 链路打通 + 16K/1M 冒烟）已完成，拿到首份 `1M/1K, 99%` 基线（`TTFT=3.70s`, `TPOT=21.69ms`, `Accept=5.14`）；正准备跑配对 A 的并发摸底 `C=4, 8, 16` 并进入 Phase 2–3 优化冲顶。
- **立即可执行的 4 条冲顶路线（按投入产出比排序）**：
  1. **摸清当前配对 A（`DP=16, block=5`）并发曲线**：跑 `MODE=bench1m D_DP=16 CONC_LIST="4 8 16" REQ_MULT=1`（同时把 D 端 `MAX_TOTAL_TOKENS` 试探拉高到 `2200000` 看能否支持每 die `bs=2` → 整机 `C=32`）。
  2. **手术刀 A（零代码改动，最快进 20ms SLA）**：拉大 **`DSPARK_BLOCK_SIZE`** 到 **`6 / 7 / 8`**（P/D 两端同步改！当前 `5.14/6.0` 未触顶；1M 下物理单步对 `verify_len` 不敏感，接受长度从 `5.14 → 6.3+` 即可把 `TPOT` 从 `21.7 ms` 直接压到 **`~17–18 ms`**！）。
     - ⚠️ 注意验证真实文本/GSM8K 下的 accept length 与精度，不要只看 random-ids 的虚高接受率。
  3. **手术刀 B（架构 A/B 对照）**：测 **配对 B** — `P(DP=8, USE_CP=0, attn_tp=2)` ↔ `D(DP=8, attn_tp=2, MAX_TOTAL_TOKENS=2200000)`，双 die 并行算 1M Decode Attention/Indexer，验证 `bs=1 (C=8)` 和 `bs=2 (C=16)` 甚至 `bs=3 (C=24)` 下的 TPOT 与总吞吐。
  4. **手术刀 C（算子/开关/源码深挖）**：
     - 抓一份紧凑（`<= 600 KB`，目标 ~40 KB）D 端 1M Decode Profile，拆解 `111.5 ms` 中 Indexer / SparseFlashMla / MoE / Draft / CPU overhead 占比；
     - A/B 测试代码库内置的 `SGLANG_DSPARK_ENABLE_MULTI_STREAM=1`、`SGLANG_OPT_DSV41_DSPARK_POST_FOLD=1`、`SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1`、`SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH=1` 等开关；
     - 若高并发（`C >= 32`）被 D 端 KV 容量或 P→D 3GB/req 传输卡死，调研并解锁 **NPU DSV4.1 `--disaggregation-decode-enable-radix-cache`**（绕过 `kv_cache_builder.py:401` 对非 C128 DSV4.1 的一刀切门禁，并严格验证 C2 state 传输、SWA tail 回收与输出精度）。
