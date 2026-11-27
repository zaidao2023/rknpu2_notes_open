# 阶段 04 · 注意力与 KV Cache

> 本阶段把视线从「量化矩阵乘」移到 Transformer 的另一半——**注意力（Attention）**。
> 精读对象：[rk_npu_attention_f16.h](rknpu2_matmul_open/include/rk_npu_attention_f16.h)、
> [rk_npu_attention_f16.cpp](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp)、
> [rk_npu_attention_f16_cache.cpp](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp)、
> [rk_npu_attention_f16_lut.h](rknpu2_matmul_open/src/rk_npu_attention_f16_lut.h)，
> 文档 [docs/ATTENTION.md](rknpu2_matmul_open/docs/ATTENTION.md)。
> 延续阶段 02 的「寄存器命令流 + dmabuf」与阶段 03 的「FP16/量化 GEMM」，注意力就是把两个 GEMM 串成一条链。

## 1. 为什么注意力是端侧部署的分水岭

阶段 03 我们啃完了 W8A8 / W4A8 / W4A4，这些都属于 **FFN（前馈网络）** 里的线性层。但一个 Transformer 层由两半组成：

```
x ──► Attention(Q,K,V) ──► 残差+Norm ──► FFN(gate/up/down) ──► 残差+Norm ──►
        ↑ 本阶段                              ↑ 阶段 03 已覆盖
```

只懂 GEMM，等于只会算 FFN。注意力才是大模型「理解上下文」的地方，也是端侧部署最难的一块，原因有三：

1. **它是两个背靠背的 GEMM，中间夹一个非线性 softmax**：`O = softmax(Q·Kᵀ/√d + mask) · V`。NPU 擅长矩阵乘，但 softmax 的行最大值、指数、归一化是「逐行」操作，必须想办法在 NPU/CPU 之间切分。
2. **它带状态——KV Cache**：自回归解码时，每生成一个 token 都要回看历史所有 token 的 K/V。把历史 K/V 缓存下来、按 NPU 喜欢的布局排好、增量追加、按需截断，就是 KV Cache 管理。
3. **它访存密集**：解码阶段 Q 只有 1 行，却要读整段 KV，算力用不满、带宽先撑爆。文档里的实测也印证了这点——把 DDR 从 2112 降到 1068 MHz，三核解码慢约 73%，而 NPU 从 1000 降到 600 MHz 只慢约 9%（[ATTENTION.md](rknpu2_matmul_open/docs/ATTENTION.md) 多核测量节）。

### 1.1 注意力数学速回顾

对单个 query 行 `q`（维度 `d`）、一段 keys `K[0..L)`、values `V[0..L)`：

```
score[j] = (q · K[j]) / √d          ← QK GEMM，NPU 做
score[j] += mask[j]                  ← 因果/布尔掩码，不可见位置置 -∞
p[j]     = exp(score[j] - max_score) ← softmax 居中 + 指数
O        = Σ_j p[j]·V[j] / Σ_j p[j]  ← PV GEMM + 归一化
```

减去行最大值 `max_score` 是 **stable softmax** 的标准技巧：防止 `exp` 上溢，且数学上等价（分子分母同乘 `exp(-max)` 抵消）。本库的 `STABLE_SOFTMAX` 模式正是这条路。

### 1.2 MHA / GQA / MQA 统一成 group

三种注意力只是「query 头数 Hq」与「KV 头数 Hkv」的比例不同：

| 形态 | Hq : Hkv | 含义 |
|---|---|---|
| MHA | 32 : 32 | 每个 query 头独享一份 KV |
| GQA | 32 : 8 | 每 `group=4` 个 query 头共享一份 KV（默认几何） |
| MQA | 32 : 1 | 所有 query 头共享一份 KV |

库用 `group = Hq / Hkv` 统一处理（[rk_npu_attention_f16_cache.cpp:44](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L44) 的 `gqa_shape`）。约束：`Hq` 必须是 `Hkv` 的正整数倍，`head_dim` 是 32 的正倍数，`Hkv ∈ 1..32`，每次调用逻辑 query 行 `1..128`（[validate, cache.cpp:29](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L29)）。

**关键布局**：把共享同一份 KV 的 `group` 个 query 头「叠」成物理行。逻辑 `qr` 行 query → 物理 `m = align_up(group*qr, 4)` 行（[Graph 构造, attention.cpp:89](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L89)）。解码 `qr=1, group=4` → `m=4`，正好喂满 NPU 的最小 M 粒度。这就是为什么 `query()` 返回的 `physical_rows` 往往大于逻辑行数。

## 2. API 形态：三个对象 + 一个纯 CPU  sizing

公开 C ABI 把注意力拆成三个生命周期对象（[rk_npu_attention_f16.h](rknpu2_matmul_open/include/rk_npu_attention_f16.h)）：

| 对象 | 职责 | 创建 |
|---|---|---|
| `config` | 几何/掩码/数值模式/核掩码 | `config_init` 默认 Hq/Hkv=32/8, d128 |
| `cache` | **每层一个**，持有 native K/V + 前缀和 + 幅值界 | `cache_create(domain,cfg)` |
| `workspace` | **可跨层共享**，持有 Q/score/partial/寄存器/描述符 + 流水 worker | `prepare(domain,cfg)` |

设计要点（[ATTENTION.md](rknpu2_matmul_open/docs/ATTENTION.md) 「Cache, workspace」节）：

- **cache 与 workspace 分离**：KV 是「每层的状态」，workspace 是「可复用的计算scratch」。顺序调用、几何相同的层共用一个 workspace；并发使用返回 `ERR_BUSY`（内部 `Lock` 原子标志，[internal.h:73](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L73)）。
- **容量 ≠ 计算长度**：reserve 了 8192 但有效长度 4096，就只算 4096。因果 prefill 只算 `align32(query_start+query_rows)`，no-mask/boolean 算 `align32(cache.length)`。
- `query()` 是**纯 CPU sizing/校验**，不开设备、不提交，返回各 buffer 字节数、`physical_rows`、`tasks`、`active_core_mask`。这也是我们在 WSL2 上能跑的部分。

核心入口：

```c
// 预填充：一段 query（可因果分块），Q/O 紧凑 [Hq, rows, d]
rk_npu_attention_f16_run(ctx, ws, kv, q, rows, query_start, out_fp32, &t, mask);
// 解码一步：先 append 一个 K/V[Hkv,d]，再跑 Q[Hq,d]
rk_npu_attention_f16_decode_step(ctx, ws, kv, q, new_k, new_v, out_fp32, &t, mask);
// 同计算，但直接写紧凑 FP16 输出，省掉整块 FP32 输出张量
rk_npu_attention_f16_run_half(ctx, ws, kv, q, rows, start, out_fp16, &t, mask);
```

`flags` 必须显式选数值模式（默认 0 会拒绝）：`FIXED_SHIFT_EXPERIMENTAL`（DPU 融合定移 exp）或 `STABLE_SOFTMAX`（行最大值居中 + NPU LUT exp，推荐）。

## 3. 整体数据通路（stable 模式时序图）

stable 模式把注意力拆成 **QK GEMM → CPU 居中 → LUT exp → PV GEMM → CPU 归一化** 五段，NPU 与 CPU 交替：

```
 CPU                          NPU (regcmd PC chain)                 DDR buffer
  │                                │                                   │
  │ pack_q：紧凑Q→native K8_M8     │                                   │ q
  │───────────────────────────────►│                                   │
  │                                │ ① QK GEMM  A=q B=Kᵀ → score       │ score(FP16)
  │                                │   N=span, K=d, n_tile=4096        │
  │                                │──────────────────────────────────►│
  │ sync_scores(FROM_DEVICE)       │                                   │
  │◄───────────────────────────────────────────────────────────────────│
  │ ② center_scores：逐行减max     │                                   │
  │   不可见位置 clamp 到 -16      │                                   │ score(居中后)
  │───────────────────────────────────────────────────────────────────►│
  │                                │ ③ LUT exp（DPU 查表，op_idx=4）   │
  │                                │   P'=g·exp(x)+delta → exponent    │ exponent(FP16)
  │                                │──────────────────────────────────►│
  │                                │ ④ PV GEMM  A=exponent B=V         │
  │                                │   N=d+1(含分母通道), K=kv_tile    │ partial(FP16)
  │                                │   满块读 cache.value，尾块读 tail │
  │                                │──────────────────────────────────►│
  │ sync_output(FROM_DEVICE)       │                                   │
  │◄───────────────────────────────────────────────────────────────────│
  │ ⑤ finish：FP32 累加各块 partial│                                   │
  │   去 LUT 偏置 delta·ΣV         │                                   │
  │   除以分母 z=P'@1-delta·count  │                                   │ O(FP32/FP16)
  ▼                                ▼                                   ▼
```

对应代码：图构建 [Graph::Graph, attention.cpp:88](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L88)，居中 [center_scores:650](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L650)，LUT 寄存器 [lut.h:6](rknpu2_matmul_open/src/rk_npu_attention_f16_lut.h#L6)，归一化 [finish:710](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L710)。

**与阶段 02/03 的衔接**：整张图最终被编码成 regcmd + `rknpu_task` 描述符 + PC chain（[attention.cpp:216-236](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L216)），和阶段 02 讲的 `write_chain`/`IOCTL_SUBMIT` 完全一致；QK/PV 两个 GEMM 直接复用阶段 03 的 FP16 GEMM body 导出器 `emit_f16_batch_tasks`（[Matmul::build, attention.cpp:26](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L26)）。**注意力没有新硬件指令，只是把已有 GEMM 按依赖关系拼成一张混合图。**

### 3.1 两个 GEMM 的几何

| GEMM | A（激活） | B（权重） | N（输出通道） | K（归约维） | 输出 |
|---|---|---|---|---|---|
| QK | q，native K8_M8 | cache.key（Kᵀ） | span（KV 位置数） | key_dim=d | score |
| PV | 概率（score 或 exponent） | cache.value / tail | **value_dim+1** | kv_tile（或尾块长） | partial |

- QK 的 `n_tile=min(span, 4096)`：长上下文要分块，见 §6。
- PV 的 `N=value_dim+1`：**多出来的 1 个通道就是分母** `Σp`。NPU 一次 GEMM 同时算出 `P@V`（128 通道）和 `P@1`（1 通道），CPU 不必再单独求和。这是把 softmax 归一化「塞进」GEMM 的巧思（[pv lambda, attention.cpp:139-160](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L139)）。

## 4. KV Cache 的 native 布局

公开输入是紧凑 FP16：`K/V = [kv_heads, length, head_dim]`。但 NPU 的 GEMM 要求 B 矩阵按 native 布局摆放，cache 的核心工作就是**把紧凑 K/V 重排成 native 布局并常驻 DDR**（[ATTENTION.md](rknpu2_matmul_open/docs/ATTENTION.md)：「Native KV is kept in DDR GEM buffers」）。

### 4.1 K：Kᵀ 的 K32 连续块

QK 里 K 作为 B 矩阵（Kᵀ），native 布局是「16 token × 32 channel」一块，块内 32 个 channel 连续（64 字节）。单 token 写入公式（[Cache::write, cache.cpp:97](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L97)）：

```cpp
key.data()[ hi*capacity*d
          + ((position/16)*(d/32) + c/32)*16 + position%16 )*32 + c%32 ]
    = k[(hi*stride + src_position)*d + c];
```

多 token load/append 直接 `memcpy` 64 字节（一个 K32 条），因为源紧凑布局里这 32 个 channel 本就连续（[cache.cpp:117-119](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L117)）。

### 4.2 V：N16/K32 stripe + 分母有效性通道

V 的 native 布局是 **N16/K32 stripe**：16 个 channel × 32 个 token × FP16 = **1024 字节**一条（[internal.h:109](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L109) 注释）。每个 KV head 的每个 block 偏移：

```cpp
int n() const { return shape.value_dim + 32; }                 // internal.h:158
size_t voffset(hi, block) = (hi*blocks + block) * n() * kv_tile; // internal.h:159
```

注意 `n() = value_dim + 32`，比 V 的 128 通道多出 32。这多出的区域里，**第一条 64 字节线存放「分母有效性通道」**：有效 token 写 `half(1)`，padding 写 0（[ones, cache.cpp:49](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L49)；[write 末尾, cache.cpp:105-106](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L105)）。

**为什么需要它？** no-mask 模式下每个 query 看「所有有效 KV」，但物理 buffer 对齐到 32/512，尾部有 padding。若 padding 的 V=0 但分母通道=1，softmax 会把 padding 也算进归一化分母，结果偏小。把 padding 的**分母有效性置 0**，PV 算 `P@1` 时 padding 贡献为 0，分子 `P@V` 也为 0（V=0），于是 padding 被干净地排除——**no-mask 无需 mask tensor 也不会归一化到物理 padding**（[ATTENTION.md](rknpu2_matmul_open/docs/ATTENTION.md)：「Padding has zero V and zero denominator validity」）。

### 4.3 两组 CPU 侧辅助数组

cache 还在 CPU 侧维护两组随 KV 更新的前缀量，供 stable softmax 用：

| 数组 | 内容 | 用途 |
|---|---|---|
| `value_total` / `value_prefix` | V 的 FP32 前缀和，每 32 token 存一个检查点 | LUT 去偏置要 `ΣV`，按可见前缀取，避免重扫整段 KV |
| `value_absmax` / `value_absmax_prefix` | V 的 FP16 幅值最大值（按位 `&0x7fff`） | 判定 FP16 PV partial 是否越界，决定 LUT 还是 CPU exp |

更新见 [add_value_sum:280](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L280)、[add_value_bound:243](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L243)。`value_sum(hi,span)` 在 span 覆盖全 cache 时取 total，否则取 `span/32` 检查点（[internal.h:172](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L172)）。

## 5. Stable softmax 与 NPU LUT 指数

这是本阶段最精彩的部分：**把指数函数也搬到 NPU 上，用查表（LUT）做**。

### 5.1 CPU 居中（center_scores）

QK 写回原始 score 后，CPU 逐行求最大值并减去，不可见位置（因果之外 / 布尔 false / padding）置 `-16`（[center_scores, attention.cpp:650](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L650)）。AArch64 上完整 8 元素组**直接用 FP16 减 + clamp**，省去「升 FP32 再降 FP16」的往返（[attention.cpp:696-703](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L696)）：

```cpp
vst1q_u16(dst, vreinterpretq_u16_f16(vmaxq_f16(
    vsubq_f16(x, vdupq_n_f16(maxima[r])), vdupq_n_f16(-16))));
```

为什么 clamp 到 `-16`？因为 LUT 的定义域就是 `[-16, 0]`，`exp(-16)≈1.1e-7` 已可忽略，当作 0 处理。

### 5.2 NPU LUT exp：两段查表 + 仿射偏置

DPU 的 LUT 单元用两段各 510 区间覆盖 `[-16,-8]` 和 `[-8,0]`，表项是 INT16（[lut.h:14-29](rknpu2_matmul_open/src/rk_npu_attention_f16_lut.h#L14)）：

```cpp
constexpr int bias = 16;
constexpr double gain = 255./256.;
value = clamp(round(exp(x) * 32768 * gain) + bias, bias, 32767);
```

即 LUT 实际输出的是 **`P' = g·exp(x) + delta`**，其中 `g=255/256`、`delta=16/32768=1/2048`。

- **为什么加正偏置 delta？** 让所有 LUT 码值为正，避开「零转换异常」，并为 carrier 保留 INT16 峰值空间。
- **为什么乘增益 g<1？** 给正偏置腾出表项峰值空间，防止 `exp(0)=1` 时 `32768+bias` 溢出 INT16。

### 5.3 CPU 去偏置归一化（finish）

偏置和增益都是「公共」的，会在归一化时抵消。PV 算出 `P'@V` 和 `P'@1` 后，CPU 做（[finish, attention.cpp:752-776](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L752)）：

```
分子 = P'@V − delta·ΣV(可见key)
分母 z = P'@1 − delta·key_count
O    = 分子 / z
```

代入 `P'=g·exp+delta`：

```
分子 = g·(exp@V) + delta·ΣV − delta·ΣV = g·(exp@V)
分母 = g·(exp@1) + delta·count − delta·count = g·(exp@1)
O    = (exp@V)/(exp@1) = softmax@V   ← g 与 delta 全部抵消
```

代码里 `delta=1.f/2048`（[attention.cpp:753](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L753)），`ΣV` 取自 §4.3 的 `value_prefix`，`key_count` 是可见前缀长度。因果模式下每行可见前缀不同，finish 用检查点 + 至多 31 个旧 token 的精确 FP32 累加还原每行的 `ΣV`（[attention.cpp:728-751](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L728)），保持与 `add_value_sum` 完全一致的累加顺序。

### 5.4 什么时候退回 CPU exp

LUT 路径有两条硬约束（[use_lut, internal.h:176](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L176)；[can_lut, internal.h:205](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L205)）：

1. **FP16 PV 幅值界**：PV partial 在 FP16 里累加 `kv_tile` 项，若 `max|V|·kv_tile·1.001 > 32752` 会越界 → 改用 CPU exp + CPU 归一化。阈值 `lut_value_limit(kv_tile)=32752/(kv_tile·1.001)`（[internal.h:59](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L59)）。
2. **任务预算**：加上 DPU exp 任务后总数不能超 4095（[lut_tasks_fit, internal.h:60](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L60)）。

设 `RK_NPU_ATTN_LUT_EXP=0` 可强制全程 CPU exp。文档实测：LUT 相对 CPU FP32 的 WikiText-2 PPL 变化约 +0.46%~+0.59%，36 层真实 QKV 回放 relative L2 均值 0.044%——**用极小精度代价换 NPU 卸载**。

### 5.5 fixed-shift 模式（对照）

`FIXED_SHIFT_EXPERIMENTAL` 走另一条路：QK GEMM 的 DPU 直接融合 exp，用固定偏置 `bias=15300.624−1477·exp_shift`（[attention.cpp:121](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L121)），因果/布尔掩码通过 mask RDMA 读入（[mask_rdma, attention.cpp:42](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L42)）。它不做行最大值居中，**数值范围由调用者负责**，所以叫 experimental。stable 模式不需要 native mask tensor（`mask_bytes=0`），更省内存。

## 6. 长上下文：QK 分块与任务预算

DPU `0x403c` 和 mask RDMA `0x5014` 的 channel 字段是 **13-bit，硬上限 8192**。有效 KV 超过 8192 就会越界。库的解法：**QK 每段最多 4096 token**（[QK_CHANNEL_TILE=4096, internal.h:24](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L24)），分别设置 K 权重/score/mask 地址；PV 仍用配置的 `kv_tile`（默认 512）。

为什么是 4096 而不是 8192？注释说这是**实测安全配方**：普通 native FP16 `N=8192` 即使输出正确，仍可能让后续 INT8 任务超时，`N=4096` 的混跑通过；内部状态原因未证实（[internal.h:19-23](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L19)）。这提醒我们：NPU 有些「能算对但会污染后续任务」的隐性边界，必须靠板端回归兜底。

每张图还需要满足 **≤4095 个任务**（[attention.cpp:187](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L187)）。`query()` 会把 QK 分块 + PV 分块 + LUT 任务全算进去，超限直接返回 `PARAM`，不保证所有 head/tile/容量组合都能跑。

## 7. KV Cache 生命周期

四个操作，对应自回归推理的不同阶段（[cache.cpp](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp)）：

| 操作 | 场景 | 关键行为 |
|---|---|---|
| `load` | 预填充一次性灌入整段 KV | 全量重排 K/V + 写分母 ones + 重置前缀和/界；`poisoned` 先置真再清 |
| `append` | 解码追加新 token | 单 token 走 scatter；多 token 走块转置；按 range 同步 |
| `reserve` | 容量不够时扩容 | 事务性拷贝旧 K/V，几何增长，受 `max_capacity` 约束 |
| `truncate` | 保留前缀（仅 stable） | 清除被丢弃的 V/分母行，恢复前缀幅值界 |

### 7.1 append：单 token vs 多 token

- **单 token 解码**（`count==1`）：用 `write()` 逐 channel scatter，注释明说「单 token 没有可测的打包收益」（[cache.cpp:150](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L150)）。
- **多 token prefill**：K 用连续 K32 `memcpy`；V 用 `f16_pack_b_native_n16_k32_update` 做 N16/K32 块转置，**只写新行**，旧 token 与 padding 保留（[cache.cpp:155-175](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L155)）。

同步按「脏范围」做：K 同步 `[first/16*16, align16(last))`，V 同步涉及的 block 与分母条（[cache.cpp:180-194](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L180)）。这正是阶段 02 学的 `rk_npu_mem_view` + `range sync` 的实战。

### 7.2 reserve：事务性扩容 + IOVA 对齐 quirks

扩容时新建 nk/nv、拷贝旧数据、swap、`++generation`（[cache.cpp:65-95](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L65)）。一个真实坑：大的非 2 幂 KV buffer 会请求 2 幂 IOVA 对齐，多个 cache 增长会耗尽 32-bit domain 里的对齐间隙；IOMMU 驱动 ≥908 时改用页对齐（`RK_NPU_MEM_IOMMU_LIMIT_IOVA_ALIGNMENT`），因为 native K/V DMA 页对齐就够（[cache.cpp:72-78](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L72)）。

### 7.3 truncate：为什么要清「LUT carrier」

LUT 给每个物理 key 都留了正偏置 carrier。截断后若被丢弃的 V/分母行还留着旧值，去偏置 `ΣV` 就会用到「死 KV」。所以 truncate 把丢弃区间的 V 与分母通道**清零并同步**，再从 `value_absmax_prefix` 恢复恰好等于保留前缀的幅值界——「一个被丢弃的高 V 不能在回滚后改变 LUT/CPU 选择」（[cache.cpp:200-241](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L200)）。

### 7.4 tail staging：不满一块的尾巴

PV 按 `kv_tile` 分块，最后一块往往不满。`stage_tail` 把这段尾块从 cache.value 拷进独立的 `tail` buffer 供 PV 用（[cache.cpp:301-334](rknpu2_matmul_open/src/rk_npu_attention_f16_cache.cpp#L301)）。它用 `epoch / owner / generation` 判断能否复用：

- 共享 workspace 顺序访问多个层 cache，即使 epoch 数值相同，`owner==identity` 也能区分是不是同一份 cache（[internal.h:103-108](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L103)）。
- 只有「显式记录的 append」才走增量更新；load/truncate 会推进 epoch，强制重排被清零的 padding，避免死 carrier 残留在 slot tail。

## 8. 两槽流水与多核

### 8.1 query-block 两槽流水

stable 多段调用默认开两槽流水（`RK_NPU_ATTN_PIPELINE=0` 关闭，workspace 创建时捕获策略）。两个独立 scratch slot 各持 Q/score/exponent/partial/寄存器/CPU scratch/tail，**完整 native K/V 与前缀检查点共享**（[ATTENTION.md](rknpu2_matmul_open/docs/ATTENTION.md) 「Query-block pipeline」节）。

重叠关系：**下一块的 QK（NPU）与已完成块的 CPU 居中并行**；LUT/PV、输出 finish、后续打包也参与流水。一个常驻 worker 做阻塞 submit，最多一个 submit 在飞，不需要异步 fence ABI 或额外 NPU 核。单段小调用（验证/解码）即使 worker 已存在也绕过它。

### 8.2 多核：按 KV head 切，不按任务数切

`core_mask` 支持 1/2/4（单核）、3（双核）、7（三核）；5/6 驱动不支持。每核拥有**连续、不相交的 KV head** 及其完整 `QK→exp→PV` 链：8 个 KV head 双核 split 4/4，三核 3/3/2（[attention.cpp:188-215](rknpu2_matmul_open/src/rk_npu_attention_f16.cpp#L188)）。

**为什么按 head 切而不是按任务数切？** 因为 QK 与 PV 之间有依赖（PV 要吃 QK 的 score）。按 raw 任务数均分会切断这条依赖链。按 head 切则每核自成闭环，**无跨核中间量、无设备 barrier**，所有分区在一次阻塞 ioctl 里一起提交，CPU 只做一次输出同步与 FP32 归一化。`core_mask()` 还会把请求核数限制到不超过 KV head 数（[internal.h:54](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L54)），结果报在 `sizes.active_core_mask`。

实测（K512，4K 缓存解码）：单/双/三核 = 1.790 / 0.941 / 0.763 ms，多核与单核输出**逐位一致**。

## 9. 三种掩码语义

| 模式 | 语义 | 计算长度 |
|---|---|---|
| `CAUSAL` | 行 r 看到绝对位置 `query_start+r` 为止 | `align32(query_start+rows)` |
| `NO_MASK` | 每个 query 看所有有效 KV，无 mask tensor | `align32(cache.length)` |
| `BOOLEAN_MASK` | 非零字节=可见，head/query/key 维可各自从 1 广播 | `align32(cache.length)` |

布尔语义对齐 PyTorch SDPA（与 `MultiheadAttention.key_padding_mask` 相反）。`version=0` 每次刷新；非零 version 可复用不变掩码，改源后必须递增 version（[boolean_mask 注释, header:20-29](rknpu2_matmul_open/include/rk_npu_attention_f16.h#L20)）。全隐藏行返回 0。因果布尔张量要把因果限制复合进 supplied mask。

## 10. 动手：WSL2 CPU-only 能跑什么

注意力的 NPU 执行需要真机，但 `test_attention_f16` 的 `cpu()` 是**纯 sizing/校验**，不开设备，可在 WSL2 host 构建里跑：

```bash
# 无参数 = 只跑 cpu() sizing 契约；--board 才上真机
./build/test_attention_f16
```

`cpu()` 校验的契约（[test_attention_f16.cpp:128-224](rknpu2_matmul_open/tests/test_attention_f16.cpp#L128)）值得逐条对照本阶段知识：

- `physical_rows`：no-mask MHA 流水默认每槽 ≤64 行，关流水回到 128；masked/GQA 保持 32 行起点。
- **active length vs capacity**：capacity 8192、length 129 → `compute_length==160`（align32），`physical_rows==4`。印证「容量≠计算长度」。
- **no-mask sizing**：`mask_bytes==0`。
- **长 QK/PV 任务数**：`tasks == 8*((span+4095)/4096 + (span+511)/512)`，即每 KV head 的 QK 分块数 + PV 分块数。
- **任务上限**：length 32768 超 4095 任务 → 返回 `PARAM`。
- **核掩码**：1/2/3/4/7 通过，5/6/8 拒绝；`active_core_mask` 被 KV head 数收敛。
- `head_dim=80`（非 32 倍数）→ 拒绝。

真机实验（需 RK3588）：

```bash
./build/test_attention_f16 --board 7 --long 512
./build/bench_attention_f16 --length 4096 --capacity 8192 --core-mask 7 \
    --key-tile 512 --loops 50 --warmup 5
```

## 11. 本阶段要点

1. **注意力 = 两个 GEMM 夹一个 softmax**：QK（N=span）→ 居中/exp → PV（N=d+1，含分母通道）。没有新硬件指令，只是把阶段 03 的 FP16 GEMM 拼成混合 regcmd 图。
2. **KV Cache 的本质是布局管理**：紧凑 FP16 → native K（K32 连续）/ V（N16/K32 stripe），常驻 DDR；分母有效性通道让 no-mask 不归一化到 padding。
3. **stable softmax 的 NPU 卸载**：CPU 减行最大值（FP16 直接减），NPU LUT 算 `P'=g·exp+delta`，CPU 去偏置归一化，g/delta 抵消；FP16 幅值界与 4095 任务预算决定何时退回 CPU exp。
4. **生命周期四操作**：load 全量重排、append 增量（单 token scatter / 多 token 块转置 + range sync）、reserve 事务扩容、truncate 清死 carrier。
5. **并行两条轴**：两槽流水重叠「下一块 QK」与「本块 CPU 居中」；多核按 KV head 切完整链，无跨核 barrier，输出逐位一致。
6. **隐性硬件边界**：QK channel 13-bit→4096 安全配方、4095 任务上限、IOVA 对齐 quirks——都靠板端回归兜底，CPU sizing 提前拒绝非法几何。

**与阶段 03 的联系**：W4A8 的「整数 correction + CPU 去偏置」与注意力的「LUT 正偏置 + CPU 去偏置」是同一种工程哲学——**让 NPU 做带公共偏置的近似计算，CPU 用精确前缀量把偏置减回去**，从而把非线性/归一化也尽量留在 NPU。

**下一步可选**：MLA（潜注意力，expanded/absorbed）、GDN（线性注意力）、融合 FFN（W4A8+SwiGLU）、MoE。它们都复用本阶段的私有 graph builder 与 KV cache 机制。