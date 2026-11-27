# 阶段 05 · MLA 潜注意力

> 本阶段精读 **MLA（Multi-head Latent Attention，多头潜注意力）**——DeepSeek / Ling 系列用来大幅压缩 KV Cache 的低秩注意力。
> 对象：[rk_npu_mla_f16.h](rknpu2_matmul_open/include/rk_npu_mla_f16.h)、
> [rk_npu_mla_f16.cpp](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp)、
> 文档 [docs/MLA.md](rknpu2_matmul_open/docs/MLA.md)。
> 它不重写注意力，而是用一组**私有 Shape 参数复用阶段 04 的 GQA 引擎**，再前后各加一个 NPU 投影 GEMM。

## 1. MLA 解决什么问题

阶段 04 的 GQA 已经靠「共享 KV 头」省了一部分缓存，但每个 KV 头仍要存 `head_dim` 维的 K 和 V。MLA 更进一步：**把 K/V 联合压缩成一个低秩 latent 向量**，缓存里只存这个 latent，用时再上投影还原。

```
标准 MHA：  缓存 K[Hkv, L, d] + V[Hkv, L, d]      ← 每头都存
GQA：       Hkv 减小（如 8）                     ← 少存几份
MLA：       缓存 c[L, rank]（rank=512，所有头共享） ← 只存一份压缩向量
            K[h] = c @ Wk[h]ᵀ，V[h] = c @ Wv[h]ᵀ   ← 用时还原
```

代价是多了投影 GEMM，收益是**缓存与带宽骤降**。端侧解码是带宽受限的（阶段 04 已证），所以 MLA 对 decode 特别有价值。本库针对 [Ling-3.0-tiny 官方配置](https://huggingface.co/inclusionAI/Ling-3.0-tiny) 固定维度（[mla.cpp:12](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L12)）：

| 常量 | 值 | 含义 |
|---|---|---|
| `H` | 16 | query 头数 |
| `C` | 512 | KV rank（latent 维度） |
| `D` | 128 | 每头 V 维度 / Q 内容维度 |
| `R` | 64 | RoPE 维度 |
| `QK` | 192 | Q/K 内容 128 + RoPE 64 |

MLA 出现在零起始层 3/7/11/15/19/23，其余注意力层是 KDA（另一种门控线性注意力，后续阶段）。

### 1.1 职责划分：kernel 只做「中间一段」

MLA 的完整链路很长，本接口**只负责中间一段**，其余交给调用方（[MLA.md](rknpu2_matmul_open/docs/MLA.md) 「输入输出」节）：

```
调用方：Q/KV 降维投影 → 两次 RMSNorm → Q 上投影 → RoPE → gate 投影
kernel：KV 上投影(或权重吸收) → Attention → 必要的 V 上投影 → gate
调用方：最终 o_proj / dense
```

所以输入已经是「半成品」：`q[Q,16,192]` 已投影+RoPE，`latent[L,512]` 已过 `kv_a_layernorm`，`rope_key[L,64]` 已 RoPE。输出 FP32 `out[Q,16,128]`，可选 `gate_logits[Q,16]`。

## 2. 两种缓存模式（本阶段核心）

设 `Wk[h]`、`Wv[h]` 均为 `[128,512]`，`c` 为归一化后的 latent。库提供两条**代数等价**的路径，由 `cfg.mode` 显式选择，API 不自动切换（[mla.h:14-17](rknpu2_matmul_open/include/rk_npu_mla_f16.h#L14)）。

### 2.1 EXPANDED：先展开再缓存（偏 prefill）

```
K[h] = concat(c @ Wk[h]ᵀ, rope_key)   → [192]
V[h] = c @ Wv[h]ᵀ                      → [128]
```

- **缓存加载/追加时**就用 NPU FP16 GEMM 把 latent 展开成每头 K192/V128，存进 native cache。
- 展开是「共享输入」的 dense GEMM：`[M,512] @ [512,4096]`（16 头 × 256 列），按 256 输出列分块，每批 ≤128 token（[Cache::expand, mla.cpp:128](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L128)）。输入只需一份，不必复制 16 份。
- Attention 直接算 192 维 QK、128 维 PV，**和阶段 04 的 GQA 几乎一样**。
- 适合**计算量大的 prefill 查询块**：展开成本摊到整段，查询时不再投影。

### 2.2 ABSORBED：权重吸收（偏 decode）

把上投影「吸收」进 Q 和输出，缓存里只留一份共享 latent：

```
q_abs[h] = q_nope[h] @ Wk[h]                 ← Q 侧吸收（NPU BMM）
score    = (q_abs @ cᵀ + q_rope @ rope_keyᵀ) / sqrt(192)
u        = softmax(score) @ c                ← PV 直接打在 latent 上
out[h]   = u @ Wv[h]ᵀ                        ← V 侧吸收（NPU BMM）
```

- cache 只有**一个共享 KV head**，16 个 Q head 都读它（`shared_kv=true` → 阶段 04 的 `h()=1`，[internal.h:157](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L157)）。
- **QK 实际是 576 维**（512 latent + 64 rope），但缩放仍是 `1/sqrt(192)`——因为内容维度只有 192，吸收不改变语义尺度（[mla.h:91](rknpu2_matmul_open/include/rk_npu_mla_f16.h#L91)）。
- 适合**带宽受限的 decode**：缓存小，每步只读一份 latent。

### 2.3 等价性与内存对比

两条路径代数等价，但 **FP16 投影发生的位置不同**（expanded 在缓存时投影 K/V，absorbed 在查询时投影 Q 和输出），所以**跨模式输出不要求逐位相同**；同一模式、同一 tile 的单/双/三核输出则逐位相同（[MLA.md](rknpu2_matmul_open/docs/MLA.md)）。

逻辑 latent 每 token `512+64=576` 个 FP16 = 1152 字节。但 QK 与 PV 要不同 native 布局，物理 cache 存两份：K 为 576 通道，PV 为 512+32 通道（含分母与 padding）。容量 4096、tile512 时：

| 模式 | K | V/latent PV | 合计 |
|---|---:|---:|---:|
| expanded | 24 MiB | 20 MiB | **44 MiB** |
| absorbed | 4.5 MiB | 4.25 MiB | **8.75 MiB** |

absorbed 把缓存压到约 1/5。注意这是 native 实际存储，不是逻辑 latent 大小；尾块、workspace、投影权重另计（共享 packed weights 8 MiB）。benchmark 预留 8192，实际固定 K/V 是 88 / 17.5 MiB——**别把 4096 的数字当 benchmark 分配值**，用 `cache_get_info` 查实际分配。

## 3. 如何复用阶段 04 的引擎

MLA 没有自己的注意力内核，它构造一个 `attention::Shape` 喂给阶段 04 的 `attention::Cache` / `attention::Workspace`（[engine_shape, mla.cpp:37](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L37)）：

```cpp
Shape engine_shape(cfg, rows) {
    key_dim   = absorbed ? C+R : QK;     // 576 或 192
    value_dim = absorbed ? C   : D;      // 512 或 128
    group     = group(cfg, rows);
    shared_kv = absorbed;                // 一份共享 latent
    scale     = 1/sqrt(192);             // 永远按内容维度缩放
    balanced_heads = absorbed && rows==1;
    row_alignment  = absorbed && rows==1 ? 2 : 4;
}
```

回顾阶段 04 的 `Shape`（[internal.h:32](rknpu2_matmul_open/src/rk_npu_attention_f16_internal.h#L32)）：`shared_kv` 让 `h()=1`，`key_dim/value_dim` 决定 native K/V 通道数，`group` 决定多少 Q 头叠成物理 M 行。**MLA 只是把这些旋钮拧到「潜注意力」档位**，QK→exp→PV 的 regcmd 图、stable LUT、多核 submit 全部照搬。

`engine_config` 还把 `query_heads=16`、`kv_heads=groups` 传给引擎（[mla.cpp:31](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L31)）——absorbed 下「KV head 数」其实是 Q 头的分组数，因为共享 latent 被多组 Q 头在 M 行内复用。

## 4. 不可变共享权重对象

`kv_b[16,256,512]` 直接对应 HF `kv_b_proj.weight[4096,512]`，每头前 128 行是 K 权重、后 128 行是 V 权重。`weights_create` 一次性把它打包成**三个 native B buffer**（[Weights 构造, mla.cpp:52-75](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L52)）：

| buffer | 形状 (n,k) | 用途 |
|---|---|---|
| `expand` | (256, 512) | expanded 展开：latent → K128+V128（共享输入 dense） |
| `absorb` | (512, 128) | absorbed Q 吸收：q_nope[128] → q_abs[512] |
| `value` | (128, 512) | absorbed V 吸收：u[512] → out[128] |

权重是**不可变共享对象**，引用计数管理（`retain/release`，[mla.cpp:73-74](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L73)）；cache/workspace 会 retain 它，调用方可提前释放自己的 handle。不同层用不同 weights/cache，workspace 绑定该层 weights。这与阶段 03 W4A8 的「不可变权重 profile」是同一种工程模式。

## 5. Projection：两种 NPU GEMM 形态

`Projection` 封装一个 FP16 GEMM（[mla.cpp:81-115](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L81)），按 `shared` 分两种：

- **shared-input dense**（expanded 展开）：`cfg.N=H*256=4096`、`n_tile=256`，输入一份 latent，一次 dense GEMM 出所有头的 K/V。用 `rk_npu_matmul_f16_prepare/run`。
- **16-head BMM**（absorb / value）：每头独立权重，`rk_npu_matmul_f16_batch_prepare/batch_run`。

输出按 native N8_M8 布局，`block(h,row,col)` 定位（[mla.cpp:108](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L108)），`copy_row` 把某头某行的连续通道拷成紧凑 FP16。这正是阶段 03 FP16 GEMM 的 batch/dense 两套 API 的实战。

## 6. Cache：展开 vs 拼接

`mla::Cache` 内含一个 `attention::Cache native`（[mla.cpp:116-174](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L116)），load/append 按模式分流：

- **absorbed → `concat`**（[mla.cpp:145](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L145)）：把 `latent[512]` 与 `rope[64]` 拼成 K576；V 直接用 latent[512]。`native.append(k, latent, count)`——**同一份 latent 既当 K 内容又当 V**。
- **expanded → `expand`**（[mla.cpp:128](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L128)）：每批 ≤128 token 跑展开 GEMM，`copy_row` 取 K 的前 128、V 的后 128，再给 K 拼上 rope64 → K192。`native.append(k, v, count)`。

大 compact load（>128 token）的 staging 是临时的，用完即释放，避免常驻第二份展开缓存（[mla.cpp:169-171](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L169)）。reserve/truncate/脏同步全部继承阶段 04 的 native cache 机制。

expanded 还有 `cache_load_expanded/append_expanded` 入口：调用方直接传已投影的 head-major `K[16,count,192]`、`V[16,count,128]`，kernel 不再投影（保留调用方的投影/量化策略，MindNano 用它维护 native KV 镜像）。此时 create/prepare 可传 NULL weights。

## 7. 查询数据通路（absorbed 时序图）

`Workspace::run`（[mla.cpp:206](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L206)）absorbed 路径四段，计时分别统计：

```
 CPU/NPU                              DDR / 输出
  │ ① query_projection_us
  │   q_nope[16,rows,128] ──absorb BMM(NPU)──► q_abs[512]
  │   拼 q_rope[64] → q[576]
  │ ② attention_us
  │   selected.run(native cache, q[576]) ──QK576→exp→PV512──► u[512] (FP32)
  │   （复用阶段 04 引擎，共享 latent K576/V512）
  │ ③ value_projection_us
  │   u FP32→FP16 ──value BMM(NPU)──► out[128]
  │ ④ gate_output_us
  │   out × sigmoid(gate_logits[h])  （FP32，按 head 广播到 128 分量）
  ▼   → output[rows,16,128] (FP32)
```

expanded 路径更短：q 已是 192 维只需重排 → 引擎直接 PV 出 128 维 → gate，**没有 Q/V 投影**（[mla.cpp:226-227, 252](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L226)）。

### 7.1 三个 workspace 与分组打包

absorbed 备有三个引擎 workspace，按 query 行数选（[mla.cpp:228](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L228)）：

| rows | workspace | group | 物理 M 行 |
|---|---|---|---|
| 1（decode） | `decode` | `ceil(16/cores)`，balanced | 单核16/双核8/三核6/5/5 |
| 2..16 | `grouped` | 4 | group×rows |
| 17..32 | `engine` | 2 | group×rows |

`group()`（[mla.cpp:26](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L26)）随核数变化：Q1 三核每组 M6，末两组补一行零——**减少同一份共享 KV 的重复读取**，并避免旧 4-head 组的 2/1/1 不均衡。K576 时仍保证 native A 落在四个 CBUF bank 内。两个投影 BMM 始终 16 头，score/partial 输出互不重叠，无跨核依赖。

### 7.2 门控（gate）

可选 `gate_logits[Q,16]` 是 `g_proj` 结果，kernel 在注意力后乘 **FP32 sigmoid**，按 head 广播到 128 个 V 分量，**没有 RMSNorm 或 SiLU**（这与 KDA 的输出门控不同）。sigmoid 用分支稳定写法（[mla.cpp:247](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L247)）：

```cpp
const float e = std::exp(-std::abs(x));
gate = x >= 0 ? 1/(1+e) : e/(1+e);   // 避免 exp 上溢
```

传 NULL 即普通无门控 MLA。

## 8. 数值模式与长上下文

- **fixed-shift**（默认 `exp_shift=4`）：沿用阶段 04 的定移 exp 近似，不做每行减最大值；Q>1 的 causal 查询用「整个有效 KV 长度」的固定 graph + mask 屏蔽未来 token，于是整段预加载 KV 的 prefill 可复用 graph、只增量更新新可见的 mask 窄带（`full_causal_prefill=true`，[mla.cpp:188](rknpu2_matmul_open/src/rk_npu_mla_f16.cpp#L188)），避免每 32 query 重建 graph。
- **stable**（`RK_NPU_MLA_F16_STABLE_SOFTMAX`）：复用阶段 04 的 NPU LUT exp + PINGPONG，PV 幅值或任务超限时退 CPU softmax，规则完全一致。
- 投影与 PV 写回 FP16；**跨 tile 归约、除分母、gate 为 FP32**。
- 长上下文 QK 每段 ≤4096 token（13-bit channel 限制 + 实测安全配方），与 GQA 同一修复；4095 任务上限照旧。
- 仍需真实权重与模型质量验证：合成数据通过不代表 BF16 模型 PPL/长上下文质量通过。

## 9. 动手：WSL2 CPU-only 契约

`test_mla_f16` 无参数跑 `cpu()`（纯 sizing，不开设备，[test_mla_f16.cpp:47](rknpu2_matmul_open/tests/test_mla_f16.cpp#L47)），逐条印证本阶段：

```bash
./build/test_mla_f16                 # cpu() 契约
./build/test_mla_f16 --board 7       # 真机：exact-softmax oracle、A/B/A、增长
./build/test_mla_f16 --board 7 --stable --long 512   # 真机 stable 长上下文
```

`cpu()` 关键断言：

- **expanded 形状**：rows1 → `physical_rows==4`，`key_bytes==16*4096*192*2`（16 头各存 K192），`output_bytes==16*128*4`。
- **absorbed 共享 latent**：capacity8192/rows5/length4097 → `compute_length==4128`（align32），`physical_rows==20`（group4×5），`key_bytes==8192*576*2`、`value_bytes==8192*544*2`（**注意是 8192 而非 16×8192——只有一份共享 K576/V544**）。
- **核掩码**：0/1/2/3/4/7 通过，5/6/8 拒绝。
- **行限**：absorbed max 32（33 拒绝），expanded max 128（129 拒绝）。
- flags 必须显式 opt-in（默认 0 拒绝）。

## 10. 本阶段要点

1. **MLA = 低秩压缩 KV**：缓存只存共享 latent `c[512]`，K/V 用时上投影还原，端侧 decode 带宽收益巨大。
2. **两种模式是同一代数的两种 FP16 调度**：expanded 缓存时展开（偏 prefill，44 MiB），absorbed 查询时吸收（偏 decode，8.75 MiB）；跨模式不逐位相同，同模式同 tile 单/多核逐位相同。
3. **absorbed 的巧思**：QK 实际 576 维但缩放仍 `1/sqrt(192)`；PV 直接打在 latent 上得 `u[512]`，再 V 吸收回 128；QK/PV 缩放与语义维度解耦。
4. **零新内核**：用私有 `Shape`（key_dim/value_dim/shared_kv/group/balanced）复用阶段 04 引擎，前后各加一个 NPU 投影 GEMM（dense 或 16-head BMM）。
5. **工程模式延续**：不可变共享权重（引用计数）、三 workspace 按行数分组打包减少共享 KV 重复读、FP32 归约/gate、QK 4096 分块、stable LUT 复用。
6. **职责边界清晰**：kernel 只做「KV 上投影/吸收 → Attention → V 上投影 → gate」，降维/RMSNorm/RoPE/o_proj 归调用方。

**与阶段 04 的联系**：GQA 是「少存几份 KV」，MLA 是「把 KV 压成一份 latent」；两者共用同一套 native cache、stable softmax、多核按 head 切分的引擎。MLA 的 `shared_kv` 就是把 GQA 的 group 推到极致（所有 Q 头共享一份），再用低秩投影补回表达力。

**下一步可选**：GDN/KDA（门控线性注意力，无 softmax 的状态空间路径）、融合 FFN（W4A8+SwiGLU）、MoE。