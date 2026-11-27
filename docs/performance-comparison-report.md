# Nemotron-Labs-Image-30B-A3B AGX Thor (T5000) 20 轮 Nsight 性能优化对比报告

## 1. 测试环境与基线口径

- **目标设备**: `192.168.1.199` (NVIDIA Jetson AGX Thor T5000, `sm_110a`, 122 GiB 统一内存, Driver `595.78`, CUDA `13.2`)
- **模型**: `nvidia/Nemotron-Labs-Image-30B-A3B` (revision `d7c2ba6a59a384080f0bdd5b1e846da03804cdd1`) + `Nemotron-Labs-Image-Tokenizer` (`l24sq_vit`)
- **推理引擎**: `vLLM 0.23.1` + `PyTorch 2.11.0+cu130`
- **固定测试口径**: 分辨率 `1024x1024`, `seed=42`, `max_tokens=4352`, 固定提示词 `"A cinematic photograph of a red fox in a snowy pine forest at dawn."`, 每轮预热 `1` 次 + 实测 `3` 次取中位数
- **独立剖析**: 每轮使用 `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node` 单独采集，剖析样本不计入延迟统计

## 2. 基线 vs 最终优化版对比

| 指标 | 基线 (Round 0) | 最终优化版 (Round 20 / Final) | 变化 / 加速比 |
|---|---:|---:|---:|
| 端到端中位耗时 (ms) | 187467.43 | **86724.15** | -53.7% (2.16x) |
| vLLM 生成阶段耗时 (ms) | 186944.80 | **86534.65** | -53.7% (2.16x) |
| 生成吞吐 (tok/s) | 22.33 | **48.25** | +116.1% (2.16x) |
| L24SQ 解码耗时 (ms) | 119.56 | **90.50** | -24.3% (1.32x) |
| 后处理与 PNG 编码 (ms) | 395.11 | **96.61** | -75.5% (4.09x) |
| 模型加载耗时 (ms) | 138605.32 | **559320.12** | +303.5% (0.25x) |
| 峰值 UMA 占用 (GiB) | 107.29 | **76.70** | -30.59 GiB |

## 3. 20 轮「Nsight 剖析 → 优化 → 复测」全量记录

| 轮次 | 优化措施 | Nsight 关键瓶颈 | 端到端 (ms) | 生成 (ms) | 解码 (ms) | 吞吐 (tok/s) | UMA (GiB) | 状态 |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 0 | 基线 (Baseline) | Eager 模式大量核发射开销 + BF16 全权重与 lm_head 访存 | 187467.43 | 186944.80 | 119.56 | 22.33 | 107.29 | BASELINE |
| 1 | 开启 CUDA Graph 与 torch.compile (enforce_eager=False) | CPU 百万级核发射与事件同步开销 (~77.5s) | 136731.92 | 136222.24 | 113.80 | 30.65 | 106.51 | KEPT |
| 2 | Mamba SSM Cache 降精度至 bfloat16 | Mamba 隐状态高精度敏感，导致图像块生成不完整 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | REJECTED (正确性失败) |
| 3 | vLLM 在线 fp8_per_channel 量化 | BF16 权重 LPDDR5X 带宽受限 (60.9 GiB) | 104111.02 | 103635.77 | 113.76 | 40.29 | 107.04 | KEPT |
| 4 | vLLM 在线 nvfp4_per_token 量化 | 不支持在线未预量化检查点启动 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | REJECTED (初始化失败) |
| 5 | MoE 后端切换为 flashinfer_cutlass | 当前构建与在线 fp8_per_channel 不兼容 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | REJECTED (初始化失败) |
| 6 | MoE 后端切换为 marlin | 不支持 fp8_per_channel 在线权重格式 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | REJECTED (初始化失败) |
| 7 | vLLM 在线 int8_per_channel_weight_only 量化 | NemotronH relu2 无 gate_proj，专家映射不支持 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | REJECTED (初始化失败) |
| 8 | MoE 后端切换为 auto 调度 | 自动选择最优本地策略 | 103224.02 | 102752.85 | 113.99 | 40.63 | 106.25 | KEPT |
| 9 | 注入 Thor 专属 Triton MoE 配置 (E=128,N=1856,fp8_w8a8) | 缺少 NVIDIA_Thor MoE 调优 JSON | 103334.07 | 102807.56 | 113.52 | 40.61 | 106.61 | NEUTRAL |
| 10 | lm_head 在线 FP8 E4M3 + torch._scaled_mm | BF16 lm_head (327680x2688) 占 27.2% GPU 时间 (31.01s) | 86986.38 | 86517.21 | 114.07 | 48.26 | 101.62 | KEPT |
| 11 | 对比 vLLM 在线 fp8 (per-tensor) | 验证 fp8 vs fp8_per_channel 吞吐差异 | 87867.85 | 87354.68 | 113.61 | 47.79 | 100.95 | REJECTED (略慢) |
| 12 | 尝试在 Fp8MoEMethod.apply 接入 M=1 MoE GEMV | torch.compile 图内符号形状绕过 Python 分支 | 86138.74 | 85668.08 | 113.88 | 48.73 | 101.89 | NEUTRAL |
| 13 | 注入 Thor 专属 Mamba SSU 配置 (headdim=64,dstate=128) | 消除 Mamba _selective_scan_update_kernel 默认配置告警 | 86156.48 | 85659.65 | 113.63 | 48.74 | 101.38 | KEPT |
| 14 | KV Cache FP8 与收紧 gpu_memory_utilization=0.58 | UMA 占用过高 (101.38 GiB)；FP8 KV 略慢故仅保留 0.58 | 88460.62 | 87942.24 | 113.83 | 47.47 | 76.03 | PARTIAL (保留 0.58) |
| 15 | 开启 enable_prefix_caching 与 max_num_seqs=1 | 短提示词 (77 tok) 下块哈希开销略大于收益 | 87354.76 | 86884.62 | 113.84 | 48.05 | 76.33 | REJECTED (略慢) |
| 16 | L24SQViT 解码器启用 Thor cuDNN_SDPA 后端 | PyTorch FA2 未针对 SM110 调优 (113.84ms -> 90.37ms) | 85894.58 | 85414.49 | 90.37 | 48.88 | 76.59 | KEPT |
| 17 | L24SQViT 解码器启用 torch.compile(max-autotune-no-cudagraphs) | 融合元素级算子，但冷启动编译 17s 且偶发重编译毛刺 | 86874.68 | 86454.24 | 56.36 | 48.29 | 76.44 | REJECTED (编译毛刺) |
| 18 | 无损快速 PNG 压缩 (compress_level=1) | PNG zlib 级别 6 耗时 368ms，降为 1 降至 97.76ms | 87103.15 | 86905.65 | 56.73 | 48.04 | 76.41 | KEPT |
| 19 | CUBLASLT_WORKSPACE_SIZE + OMP_NUM_THREADS=4 + cuDNN v8 | 调优库工作区与线程数（剔除不兼容的 expandable_segments） | 86306.69 | 86118.88 | 90.41 | 48.48 | 76.55 | KEPT |
| 20 | 最终集成候选复测与最终 Nsight 轨迹验证 | 全栈稳态复测与最终核函数分布确认 | 86724.15 | 86534.65 | 90.50 | 48.25 | 76.70 | FINAL |

---

## 4. AGX Orin 64GB (`192.168.1.86`, `sm_87`) 20 轮 Nsight 性能优化对比

### 4.1 Orin 测试环境与基线口径

- **目标设备**: `192.168.1.86` (NVIDIA Jetson AGX Orin 64GB, `sm_87`, 61 GiB 统一内存, L4T R39.2.1 / JetPack 7.2.1, Driver `595.78`, CUDA `13.2`)
- **基础镜像与引擎**: `registry.lazycat.cloud/catdogai/minimax-h3:runtime-orin-vllm-0.7.0` (`vLLM 0.20.0` + `PyTorch 2.11.0` + `flash_attn 2.8.3` + `triton 3.5.1`)
- **关键架构适配**: `sm_87` 无硬件 FP8 Tensor Core，在线量化采用 `fp8` + Marlin W8A16；在 [sitecustomize.py](file:///home/andy/lzc-aipod-nemotron-labs-image-30b-a3b/runtime/sitecustomize.py) 中修复 `Fp8OnlineMoEMethod` 对非门控 `relu2` MoE 的 `w13_weight` 维度（内存由 47+ GiB 降至 `32.14 GiB`），并通过 `prepare_fp8_layer_for_marlin` / `apply_fp8_marlin_linear` 为 `lm_head` 启用 `sm_87` Marlin FP8 加速
- **固定测试口径**: 分辨率 `1024x1024`, `NEMOTRON_TEMP=0.0`, `seed=42`, `max_tokens=4352`, 固定提示词 `"A cinematic photograph of a red fox in a snowy pine forest at dawn."`, 每轮预热 `1` 次 + 实测 `3` 次取中位数；另用无损 BF16 分片（与 vLLM 在线 `FP32 -> BF16` 降精度等价）消除 61 GiB UMA 上的 `kswapd0` 页缓存抖动

### 4.2 Orin 基线 vs 最终优化版对比

| 指标 | 基线 (Orin R0) | 最终优化版 (Orin R20 / Final) | 变化 / 加速比 |
|---|---:|---:|---:|
| 端到端中位耗时 (ms) | 432780.85 | **108084.07** | -75.0% (**4.00x**) |
| vLLM 生成阶段耗时 (ms) | 432384.84 | **107692.13** | -75.1% (**4.01x**) |
| 生成吞吐 (tok/s) | 9.66 | **38.77** | +301.3% (**4.01x**) |
| L24SQ 解码耗时 (ms) | 266.18 | **261.90** | -1.6% (1.02x) |
| 后处理与 PNG 编码 (ms) | 127.38 | **127.96** | +0.5% (1.00x) |
| 峰值 UMA 占用 (GiB) | 44.68 | **44.61** | -0.07 GiB (61 GiB 内余量 >16 GiB) |

### 4.3 Orin 20 轮「Nsight 剖析 → 优化 → 复测」全量记录

| 轮次 | 优化措施 | Nsight 关键瓶颈 / 现象 | 端到端 (ms) | 生成 (ms) | 解码 (ms) | 吞吐 (tok/s) | UMA (GiB) | 状态 |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 0 | Orin 基线 (Eager + `fp8` + 非门控 MoE 补丁) | Eager CPU 核发射开销占 ~290s；BF16 `lm_head` 占 GPU 时间 `29.1%` (81.71s) | 432780.85 | 432384.84 | 266.18 | 9.66 | 44.68 | BASELINE |
| 1 | 开启 CUDA Graph 与 `torch.compile` (`enforce_eager=0`) | 消除百万级 Eager 核发射与流同步等待 | 125348.86 | 124924.90 | 293.45 | 33.42 | 47.60 | KEPT |
| 2 | 尝试 `mamba_ssm_cache_dtype=bfloat16` | vLLM 0.20.0 `CacheConfig` 仅允许 `auto/float32/float16` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | REJECTED (配置不支持) |
| 3 | `lm_head` 启用 `sm_87` Marlin FP8 (`apply_fp8_marlin_linear`) | `cutlass_80_bf16` (`29.1%`) 替换为 `marlin::Marlin`（微基准 `23.12ms -> 5.71ms`） | 108165.96 | 107745.87 | 288.40 | 38.75 | 43.30 | KEPT |
| 4 | 开启 `kv_cache_dtype=fp8` (`gpu_mem_util=0.70`) | 增大 KV 预留但吞吐略降且 UMA 升至 `54.12 GiB` | 108336.88 | 107914.10 | 287.96 | 38.69 | 54.12 | REJECTED (UMA 升高) |
| 5 | 收紧 `gpu_memory_utilization=0.68` | 控制 UMA 分配上限，保持吞吐稳定 | 108117.22 | 107696.85 | 287.33 | 38.77 | 50.26 | KEPT |
| 6 | L24SQViT 解码器尝试 `NEMOTRON_CUDNN_SDPA=1` | Orin 镜像已内置 `flash_attn 2.8.3`，cuDNN SDPA 略慢 | 108257.97 | 107838.96 | 288.80 | 38.72 | 50.22 | REJECTED (保持 FA2) |
| 7 | L24SQViT 解码器尝试 `torch.compile` (`NEMOTRON_DECODER_COMPILE=1`) | `_get_rope_cache` 触发 CUDA Graph 覆写冲突 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | REJECTED (编译报错) |
| 8 | 启用快速无损 PNG 压缩 (`NEMOTRON_PNG_COMPRESS_LEVEL=1`) | 优化后处理编码路径 | 108079.66 | 107660.70 | 288.68 | 38.78 | 50.20 | KEPT |
| 9 | 注入 `CUBLASLT_WORKSPACE_SIZE=65536` + `OMP_NUM_THREADS=4` + `cuDNN v8` | 固定库工作区与宿主机线程数 | 108079.57 | 107660.21 | 288.53 | 38.78 | 50.24 | KEPT |
| 10 | 尝试 `CUBLAS_WORKSPACE_CONFIG=:65536:8` 强制确定性工作区 | 改变归约顺序导致生成视觉网格 `(65, 64) != (64, 64)` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | REJECTED (正确性失败) |
| 11 | 开启 `enable_prefix_caching=1` | 短提示词 (77 tok) 块哈希开销略高于收益且 UMA 升至 `53.72 GiB` | 108638.10 | 108220.43 | 288.25 | 38.58 | 53.72 | REJECTED (略慢) |
| 12 | 收紧 `max_num_batched_tokens=2048` | 减小 chunked-prefill 缓冲占用并提升稳态 | 108048.67 | 107627.42 | 288.65 | 38.79 | 54.37 | KEPT |
| 13 | 进一步收紧 `gpu_memory_utilization=0.63` | 显著压低 61 GiB UMA 峰值至 `47.37 GiB` | 107992.81 | 107572.19 | 288.76 | 38.81 | 47.37 | KEPT |
| 14 | 探测 `gpu_memory_utilization=0.60` | UMA 降至 `44.89 GiB`，但冷启动清理页缓存后 KV 处于临界点 | 107926.50 | 107505.71 | 288.28 | 38.84 | 44.89 | PARTIAL (最终取 `0.63` 保稳态) |
| 15 | 启用进程内 EngineCore (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) | 消除跨进程 ZMQ IPC 与并发抢占，解码耗时 `288.28ms -> 261.98ms` | 108017.19 | 107624.13 | 261.98 | 38.79 | 47.67 | KEPT |
| 16 | 尝试 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 与 vLLM V1 内存池不兼容导致 EngineCore 启动失败 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | REJECTED (启动失败) |
| 17 | 组合 `gpu_memory_utilization=0.58` + 进程内 EngineCore | 峰值 UMA 压低至 `41.63 GiB`，但可用 KV 余量过小 | 108141.38 | 107749.74 | 261.89 | 38.75 | 41.63 | NEUTRAL |
| 18 | 显式指定 `moe_backend=marlin` (`0.60` + 进程内 EngineCore) | 锁定 Marlin W8A16 MoE 路径，创下最快吞吐 `38.87 tok/s` | 107795.71 | 107400.49 | 262.16 | 38.87 | 43.61 | KEPT |
| 19 | 尝试切换 `VLLM_ATTENTION_BACKEND=FLASHINFER` | `sm_87` 下 FlashInfer 略慢于默认 FlashAttention | 107984.14 | 107589.78 | 261.88 | 38.80 | 43.17 | REJECTED (保持 FA) |
| 20 | 最终稳态集成复测 (`0.63` + `marlin` + `InprocClient`) + `nsys` 轨迹验证 | Marlin W8A16 占 GPU 时间 `82.8%` (`marlin` `54.1%` + `marlin_moe_wna16` `28.7%`) | 108084.07 | 107692.13 | 261.90 | 38.77 | 44.61 | FINAL |

---

## 5. 双平台最终性能横向对比 (Thor vs Orin 64GB)

| 平台 | 硬件 / 架构 | 端到端耗时 (ms) | 生成吞吐 (tok/s) | 较各自基线加速 | 峰值 UMA 占用 (GiB) |
|---|---|---:|---:|---:|---:|
| **AGX Thor T5000** (`192.168.1.199`) | `sm_110a` / 122 GiB | **86724.15** | **48.25** | **2.16x** (187.47s → 86.72s) | **76.70** |
| **AGX Orin 64GB** (`192.168.1.86`) | `sm_87` / 61 GiB | **108084.07** | **38.77** | **4.00x** (432.78s → 108.08s) | **44.61** |
