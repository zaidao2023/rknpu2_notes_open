# 阶段 08 · 融合 FFN（W4A8 + SwiGLU 稠密路径）

> 本阶段把 **阶段 03 的量化 GEMM** 与 **激活函数** 完整串起来，精读稠密 FFN 的融合实现——它正是 **阶段 07 MoE 单专家的原型**：MoE 的每个路由专家，本质就是一个「gate/up → SwiGLU → Down」的稠密 FFN，只是外面多了一层路由调度。
> 对象：[rk_npu_w4a8.h](rknpu2_matmul_open/include/rk_npu_w4a8.h)、
> [rk_npu_w4a8.cpp](rknpu2_matmul_open/src/rk_npu_w4a8.cpp)、
> [rk_npu_w4a8_swiglu.cpp](rknpu2_matmul_open/src/rk_npu_w4a8_swiglu.cpp)、
> [rk_npu_swiglu_fp32_neon.h](rknpu2_matmul_open/src/rk_npu_swiglu_fp32_neon.h)、
> [rk_npu_w4a8_chain.cpp](rknpu2_matmul_open/src/rk_npu_w4a8_chain.cpp)。
> 核心思想：**不落地完整的 FP32 gate/up 张量**，CPU 消费者直接从 NPU 的 INT16 整数 partial 重建、反量化、激活、写 middle；FFN 再把 SwiGLU 顺手算出的逐行 maxabs 复用给 Down，**省掉一次 middle 全行扫描**。

## 1. 为什么要「融合」FFN

一个标准 SwiGLU FFN 有三步（H=hidden，F=intermediate）：

```
gate = x @ Wgateᵀ        up = x @ Wupᵀ         ← 两个 [M,H]@[H,F] GEMM
middle = SiLU(gate) * up = (gate/(1+exp(-gate))) * up   ← 逐元素激活
out  = middle @ Wdownᵀ                          ← 一个 [M,F]@[F,H] GEMM
```

朴素实现会 materialize 三个 FP32 张量 `gate[M,F]`、`up[M,F]`、`middle[M,F]`，每个都要写回内存再读出来。端侧带宽宝贵，融合做两件事：

1. **gate/up 合并成一次 GEMM**：权重排成 `[H, 2F]`，gate 列在前 F、up 列在后 F。一次 `[M,H]@[H,2F]` 同时出两半，少读一遍输入 x、少一个 kernel。
2. **激活直接吃整数 partial**：NPU 算完输出的是 INT16 整数 partial（MSD 高位/低位拆分），CPU 消费者**在寄存器里**完成「INT4 重建 → ×scale 反量化 → SwiGLU → 写 middle」，**完整的 FP32 gate/up 张量从不落地**。

这就是 [run_swiglu_f32](rknpu2_matmul_open/include/rk_npu_w4a8.h#L148) 的契约：`cfg.N=2F`，输出 `middle[M,F]`，`reduce_us` 已含激活耗时。而 [run_ffn_f32](rknpu2_matmul_open/include/rk_npu_w4a8.h#L170) 再把 Down 接上，形成完整 FFN。

### 1.1 与 MoE 的关系

| | 稠密 FFN（本阶段） | MoE 单专家（阶段 07） |
|---|---|---|
| gate/up 量化 | **W4A8**（INT4 权重） | W8A8（INT8 权重）或 W4 |
| 激活量化舍入 | **round_away**（远离零） | **nearest-even**（银行家舍入） |
| middle 来源 | SwiGLU 直接写 FP32 middle | SwiGLU + **再量化**成 Down 的 INT8 输入 |
| Down 输入 scale | **复用** SwiGLU 算出的 maxabs | 融合 kernel 内 maxabs → 量化 |
| 调度 | 单 workspace，无路由 | gather + 贪心核平衡 + slot paging |

可以把本阶段看作 MoE 的「单专家、无路由、W4 权重」特例。两者共用同一个 **degree-7 FP32 exp NEON 内核**（[rk_npu_swiglu_fp32_neon.h](rknpu2_matmul_open/src/rk_npu_swiglu_fp32_neon.h)），这是理解「激活如何在端侧低成本算」的关键。

## 2. W4A8 量化回顾：INT8 激活拆成两行 INT4

阶段 03 已讲过 W4A8/W4A4，这里聚焦融合 FFN 依赖的几个契约（[rk_npu_w4a8.h:129-146](rknpu2_matmul_open/include/rk_npu_w4a8.h#L129)）：

- **权重**：`B[K,N]` 每个逻辑 INT4 code ∈ [-8,7]，zero point 0；`w_scale[N]` 逐输出通道 FP32 正有限 scale，创建时原样拷贝。
- **分解偏置**：创建时计算 `8*Σ_k B[k,n]` 存进 `correction[N]`（INT32）。这不是模型的 additive bias，而是 INT4→无符号 nibble 拆分引入的常数补偿，**模型的线性 bias 要另外加**。
- **激活动态量化**：逐 token 求 `s[m] = max(maxabs(A[m,:])/127, FLT_MIN)`，全零行用 scale=1；`q = clamp(round_away(A * (1/s)), -127, 127)`。**同一个全行 scale 被所有 K 切片共用**。
- **拆两行 INT4**：INT8 的 q 拆成高 4 位行 + 低 4 位行，物理 M 翻倍（`backend_config` 里 `out.M = cfg.M*2`，[rk_npu_w4a8.cpp:65](rknpu2_matmul_open/src/rk_npu_w4a8.cpp#L65)），交给 W4A4 后端执行。**不 materialize 完整 INT8 激活**，量化直接写 packed 高/低行。

量化打包的核心在 [pack_impl](rknpu2_matmul_open/src/rk_npu_w4a8_quant.cpp#L87)：

```cpp
// 标量路径（quant.cpp:119-129）：round_away + 高/低 nibble 拆分
const int code = int(std::max(-127.f, std::min(127.f,
                   std::round(value(src[j]) * input.inverse[m]))));   // 远离零舍入
const uint8_t q = uint8_t(code), h = q >> 4, l = (q & 15) ^ 8;        // 高4位 / 低4位^8
```

`std::round` 是「远离零」舍入（0.5→1，-0.5→-1），与 MoE 的 nearest-even 不同——这是两条路径**有意为之**的差异，融合 FFN 测试用 bitwise memcmp 验证一致性时以此为基准。低 nibble `^8` 是把 [-8,7] 的有符号低位映射到无符号存储，重建时再补偿回来。

scale 计算在 [scales_impl](rknpu2_matmul_open/src/rk_npu_w4a8_quant.cpp#L52)，AArch64 用 NEON 同时求 maxabs 和「非有限检测」：

```cpp
const auto bits = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x7fffffff)); // 取绝对值位
invalid = vorrq_u32(invalid, vcgeq_u32(bits, vdupq_n_u32(0x7f800000)));         // ≥Inf 即位模式非有限
vmax = vmaxq_f32(vmax, vabsq_f32(x));
...
const float s = maximum == 0 ? 1.0f : std::max(maximum / 127.0f, FLT_MIN);      // quant.cpp:80
```

用**无符号位模式比较** `≥0x7f800000` 一次性抓住 +Inf、-Inf、NaN（NaN 位模式也 ≥Inf），比逐个 `isfinite` 快。提交前拒绝非有限激活，避免污染 NPU。

## 3. SwiGLU 融合 epilogue：从整数 partial 到 middle

融合的关键在 CPU 消费者 [finish_swiglu](rknpu2_matmul_open/src/rk_npu_w4a8_swiglu.cpp#L12)。它是个三模板参数内核 `<First, Two, Collect>`：

- `First`：是否第一个 K wave（决定要不要读 INT32 accumulator 里的历史累加）；
- `Two`：是否**两个 K wave 一起消费**（避免中间 INT32 accumulator 的写回/读出）；
- `Collect`：是否顺手收集逐行 maxabs（给 FFN 的 Down 复用）。

### 3.1 INT4 重建 + 反量化

NPU 输出的是 INT16 partial，高 4 位行和低 4 位行分开存。重建一个逻辑 INT32 点积：

```cpp
// swiglu.cpp:38-41（NEON）：correction + 16*high + low
auto g0 = vaddw_s16(vmlal_n_s16(vld1q_s32(gc), vget_low_s16(gh), 16), vget_low_s16(gl));
//                    └─ INT32 修正 ─┘  └─ 高位×16 累加 ─┘            └─ 低位 widening 加 ─┘
```

`vmlal_n_s16(..., 16)` 把高位 INT16 ×16 累加进 INT32，`vaddw_s16` 再把低位 widening 相加——一条指令链完成 `16*high + low + correction`。然后反量化：

```cpp
// swiglu.cpp:55-58：×a_scale[m] ×w_scale[n]
const auto gf0 = vmulq_f32(vmulq_f32(vcvtq_f32_s32(g0), as), vld1q_f32(gscale));
```

注意 gate 和 up 的权重 scale 偏移：`gscale = w_scale + n0 + nb`，`uscale = gscale + F`（[swiglu.cpp:53-54](rknpu2_matmul_open/src/rk_npu_w4a8_swiglu.cpp#L53)）——因为权重列布局是 `[gate(F), up(F)]`，up 的 scale 正好在 gate 之后 F 个。重建出的 FP32 gate/up 暂存在栈上 `gates[32]/ups[32]`，**不写回大张量**。

### 3.2 两个 K wave 一起消费

当 `wave_count()==2` 时，[run_locked](rknpu2_matmul_open/src/rk_npu_w4a8.cpp#L133) 传入 `w4a8_reduce_two` 消费者，`Two=true`：

```cpp
// swiglu.cpp:43-50：第二个 partial 直接累加进寄存器，不经 INT32 accumulator
g0 = vaddw_s16(vmlal_n_s16(g0, vget_low_s16(gh1), 16), vget_low_s16(gl1));
```

普通路径每个 wave 都要把 partial 累加进 `accumulator[M,N]`（INT32），最后一个 wave 再读出来反量化。两 wave 融合后，**第二个 partial 直接在寄存器里加到第一个上**，省掉一次 `M*N` INT32 的写内存 + 读内存。这正是头文件强调的「Exactly two K waves are consumed together, avoiding the intermediate INT32 accumulator write/read」（[rk_npu_w4a8.h:160-162](rknpu2_matmul_open/include/rk_npu_w4a8.h#L160)）。

### 3.3 工作划分：行/N32 对

[reduce_swiglu](rknpu2_matmul_open/src/rk_npu_w4a8_swiglu.cpp#L93) 用 OpenMP 把任务切成「一行 × 一个 N32 块」的工作单元（含不完整的末尾 M panel），按 `jobs*id/workers` 静态分给各线程。每线程把 maxabs 写进自己的 `row_maxima[id*stride + m]`，**无锁、无共享缓存行竞争**。`W4A8SwiGLUPair`（[cpu.h:15-19](rknpu2_matmul_open/src/rk_npu_w4a8_cpu.h#L15)）在 workspace 创建时一次性算好 gate/up partial 与 accumulator 的偏移，run 时零分配。

## 4. degree-7 FP32 exp：激活如何在端侧低成本算

SwiGLU 的 SiLU 需要 `exp(-gate)`。端侧没有快速 `expf` 硬件指令，本库用 **degree-7 多项式 + 位运算重构 2^n** 的 NEON 内核 [apply16](rknpu2_matmul_open/src/rk_npu_swiglu_fp32_neon.h#L13)，一次处理 16 个 float（4 条 Horner 链并行）：

```cpp
// 1) 区间归约：把 exp(x) 拆成 2^n * exp(r)，r∈[-ln2/2, ln2/2]
x = clamp(x, -80, 80);                                  // 分支自由饱和
n = round(x * 1.4426950408889634 + 0.5);                // log2(e)，取整指数
r = x - n*0.693145751953125 - n*1.428606765330187e-6;   // ln2 拆高低两段减，保精度
// 2) degree-7 Horner 求 exp(r) ≈ 1 + r + r²/2 + ... + r⁷/5040
p = 1/5040; step(1/720);step(1/120);step(1/24);step(1/6);step(.5);step(1);step(1);
// 3) 位运算重构 2^n：(n+127)<<23 直接拼出 FP32 指数位
power = reinterpret((n + 127) << 23);
d = 1 + p * power;                                      // 1 + exp(-gate)
// 4) SiLU：gate<-80 → 带符号零，否则 gate/d
y = (gate < -80) ? -0.f : gate / d;
result = y * up;                                        // SwiGLU
```

几个端侧取舍要点（[neon.h:6-11](rknpu2_matmul_open/src/rk_npu_swiglu_fp32_neon.h#L6) 注释明确声明）：

- **饱和到 [-80,80]**：防止 `(n+127)<<23` 指数位重构溢出回绕。gate<-80 时 `exp(-gate)` 极大，SiLU≈0，直接映射到**带符号零**，截断极小负尾。
- **不保留 exact expf 舍入与非有限语义**：这是近似多项式，**没有 FP64/标量 fallback**。追求与 `std::exp` 逐位一致的场景不适用。
- **ln2 拆两段**（0.693145751953125 + 1.428606765330187e-6）：单精度 ln2 减大数会丢精度，拆高低两段做 Cody-Waite 归约保住有效位。
- **Collect 模板**：`store` lambda 在写 result 的同时，用 `vandq_u32(..., 0x7fffffff)` 取绝对值位、`vmaxq_u32` 累积 maxabs，**结果还在寄存器里就顺手收完**，零额外内存遍历。

这个内核与阶段 07 MoE 共用，是「激活函数端侧化」的范本：用多项式 + 位技巧换硬件指令缺失，用模板参数把「是否收 maxabs」编译期分支掉。

## 5. run_ffn_f32：scale 复用，省掉一次全行扫描

完整 FFN 的入口 [run_ffn_f32](rknpu2_matmul_open/src/rk_npu_w4a8.cpp#L354) 把两个 workspace 串起来：

```cpp
// rk_npu_w4a8.cpp:375-376
rc = run_locked(gate_up, gate_up_weights, A, middle, false, &t.gate_up,
                /*swiglu=*/true, /*collect=*/true);                 // 顺手收 middle 的 maxabs
if (!rc) rc = run_locked(down, down_weights, middle, C, false, &t.down,
                /*swiglu=*/false, /*collect=*/false, /*scale_source=*/gate_up);  // 复用上游 scale
```

关键在 `scale_source=gate_up`。看 [run_locked:114-121](rknpu2_matmul_open/src/rk_npu_w4a8.cpp#L114)：

```cpp
const float *scales   = scale_source ? scale_source->scales.data()   : ws->scales.data();
const float *inverse  = scale_source ? scale_source->inverse.data()  : ws->inverse.data();
if (!scale_source) {                       // 只有无上游时才扫描激活
    rc = w4a8_scales(A, half, c.M, c.K, ...);
    t.activation_scan_us = elapsed(start);
}
```

- gate_up 阶段 `collect=true`：SwiGLU 写 middle 的同时，`finish_swiglu<...,Collect=true>` 把每行 maxabs 收进 `row_maxima`，run 末尾 [w4a8_finish_scales](rknpu2_matmul_open/src/rk_npu_w4a8_quant.cpp#L145) 把它 finalize 成 `gate_up->scales/inverse`。
- down 阶段 `scale_source=gate_up`：**直接引用上游算好的 scale/inverse，不再扫描 middle**。所以 `down.activation_scan_us == 0`（测试 [test_w4a8_ffn.cpp:81](rknpu2_matmul_open/tests/test_w4a8_ffn.cpp#L81) 断言）。

为什么能复用？因为 Down 的输入就是 middle，而 middle 的逐行 maxabs 已经在 SwiGLU 写它的时候**从结果寄存器里**收完了——再扫一遍纯属浪费。这是融合 FFN 相对「分开调 run_swiglu + run_f32」的核心收益。

### 5.1 非有限 middle 在 Down 提交前拒绝

[w4a8_finish_scales:153](rknpu2_matmul_open/src/rk_npu_w4a8_quant.cpp#L153)：

```cpp
if (bits >= 0x7f800000u) return RK_NPU_ERR_PARAM;   // 无符号 maxabs 保留了非有限位模式
```

如果 gate/up 权重 scale 过大导致 middle 溢出成 Inf/NaN，maxabs 位模式 ≥Inf，**在 Down 提交前就返回 PARAM**。测试 [nonfinite_middle](rknpu2_matmul_open/tests/test_w4a8_ffn.cpp#L103) 验证：`gate_up.submit_us>0`（上游确实跑了）但 `down.submit_us==0`（下游没提交），且 workspace 仍可复用。

### 5.2 入口校验与双 workspace 锁

[run_ffn_f32:358-372](rknpu2_matmul_open/src/rk_npu_w4a8.cpp#L358) 的契约：

- `gate_up != down`、`middle != C`、`A != C`（互不别名）；
- `gate_up.N/2 == down.K`、两者 M 相同、ctx/domain 相同；
- gate_up 必须 effective CPU reduction（[validate:86](rknpu2_matmul_open/src/rk_npu_w4a8.cpp#L86) 拒绝 `npu_reduce || N%64`）；Down 则支持任意 backend/layout/pipeline；
- 两个 `WorkspaceLock` 在整个阻塞调用期间持有，并发调用返回 BUSY。

`middle` 既是输出又是 scratch，成功后仍可用。任何失败 middle/C 内容未定义。

## 6. CHAIN 流水线：一次提交跑完所有 K wave

三种 pipeline（[rk_npu_w4a8.h:16-20](rknpu2_matmul_open/include/rk_npu_w4a8.h#L16)）：SERIAL（逐 wave 提交+归约）、PIPELINED（提交与归约重叠）、**CHAIN**（打包全部 K，一次提交，CPU 归约所有 native partial）。

[W4A8Chain::prepare](rknpu2_matmul_open/src/rk_npu_w4a8_chain.cpp#L59) 在创建时就把所有 wave × 所有 tile 的 regcmd 链建好，**每个选中的核拥有一条贯穿全部 K wave 的 PC chain**，CPU 所有权只在首尾转移（[chain.h:9-11](rknpu2_matmul_open/src/rk_npu_w4a8_chain.h#L9)）。[run](rknpu2_matmul_open/src/rk_npu_w4a8_chain.cpp#L99) 流程：

```
bind(weights)            ← 仅当 dma_addr 变化才 patch 权重地址（chain.cpp:33-45）
input.begin_cpu_write → pack 全部 wave → end_cpu_access     ← 一次输入同步
do_submit_multicore      ← 一次提交所有核所有 wave（chain.cpp:126）
partial.begin_cpu_read → reduce → end_cpu_access            ← 一次输出同步
```

CHAIN 的归约同样支持两 wave 融合（[chain.cpp:136-137](rknpu2_matmul_open/src/rk_npu_w4a8_chain.cpp#L136)）：

```cpp
if (p.waves.size()==2 && reduction.swiglu_pairs)
    rc = w4a8_reduce_two_tiles(reduction, p.cfg, src, src + p.partial_stride/2);
else for (w...) rc = w4a8_reduce_tiles(...);   // 逐 wave
```

CHAIN 把「多次 ioctl 提交 + 多次 cache sync」压成「一次提交 + 首尾各一次 sync」，对 K 大、wave 多的 FFN 收益明显。代价是 partial 缓冲要保留**所有 wave**（`partial_bytes = stride * wave_count`，[chain.cpp:56](rknpu2_matmul_open/src/rk_npu_w4a8_chain.cpp#L56)），内存换提交开销。注意 CHAIN 不支持 NPU reduction（[rk_npu_w4a8.cpp:179](rknpu2_matmul_open/src/rk_npu_w4a8.cpp#L179) 直接 PARAM）。

## 7. 数值契约与边界

融合 FFN 的精确性保证（[rk_npu_w4a8.h:135-146](rknpu2_matmul_open/include/rk_npu_w4a8.h#L135)）：

- **整数 MSD 重建精确**：用 certified k_tile 时，`16*high+low+correction` 的 INT32 重建无误差；实验性 `RK_NPU_W4A8_K_TILE_MULTIPLIER>1` 可能允许 INT16 饱和，**放弃此保证、无运行时检测/重试**。
- **量化与最终浮点转换仍舍入**：`round_away` 量化、FP32→FP16 一次性 cast，FP16/FP32 输出可能溢出。
- **scale 边界**：全零行 scale=1；非零行 `max(maxabs/127, FLT_MIN)`；subnormal maxabs 被抬到 FLT_MIN。`w4a8_finish_scales` 对非有限 maxabs 返回 PARAM。
- **SwiGLU 近似**：degree-7 exp 不保留 exact expf 舍入，gate<-80→带符号零（见 §4）。

这些边界正是 CPU-only 测试 [scale_boundaries](rknpu2_matmul_open/tests/test_w4a8_ffn.cpp#L18) 覆盖的内容。

## 8. WSL2 CPU-only 验证

无 RK3588 设备也能验证融合 FFN 的**数值内核与 scale 契约**，两个测试目标：

```bash
# 脚本：H:\work\deploy_model\build_ffn_wsl.sh
cmake --build build-host --target test_w4a8_ffn test_w4a8_swiglu -j16
./build-host/test_w4a8_ffn --cpu      # 只跑 scale_boundaries（无需设备）
./build-host/test_w4a8_swiglu --cpu   # scalar_error + native_reduction 全几何
ctest --test-dir build-host -R "w4a8_ffn_cpu|w4a8_swiglu_cpu" --output-on-failure
```

实测输出（WSL2 Ubuntu-20.04，conda GCC 16）：

```
PASS FFN row scales: zero/subnormal/FLT_MIN/nonfinite and null API
PASS activation scalar maximum relative error 0
PASS fused native reduction: full bitwise output, guards, >2^24, panel/tail, waves1/2/5 threads1..4
100% tests passed, 0 tests failed out of 2
```

- **test_w4a8_ffn --cpu**（[main:146-162](rknpu2_matmul_open/tests/test_w4a8_ffn.cpp#L146)）：只跑 `scale_boundaries()`，验证 `w4a8_finish_scales` 的零/subnormal/FLT_MIN/非有限边界与 null API 返回 PARAM，然后 `return 0` 跳过设备部分。
- **test_w4a8_swiglu --cpu**（[main:245-251](rknpu2_matmul_open/tests/test_w4a8_swiglu.cpp#L245)）：跑 `scalar_error()` + `native_reduction()`，遍历 M∈{1,2,4,8,64,65,128}、F∈{32,96,128,9728}、threads∈{1..4}、waves∈{1,2,5}、panel/native，**直接调 CPU 归约内核**验证 bitwise 输出、guard 带、>2^24 大数、末尾 panel。这是融合 epilogue 最完整的 CPU 验证。

设备相关的 `one()`（run_ffn vs 分开调 run_swiglu+run_f32 的 bitwise 一致性、16-float guard、scale 复用断言）需要 `rk_npu_open` 真实设备，CPU-only 模式跳过。

## 9. 关键要点

1. **融合 = 不落地中间 FP32 张量**：gate/up 合并一次 GEMM，CPU 消费者直接从 INT16 partial 在寄存器里重建→反量化→激活→写 middle。
2. **两 K wave 一起消费**省掉中间 INT32 accumulator 的写回/读出（`Two=true` 模板）。
3. **scale 复用是 FFN 的核心收益**：SwiGLU 写 middle 时从结果寄存器顺手收 maxabs，Down 直接引用，`down.activation_scan_us==0`，省一次全行扫描。
4. **degree-7 FP32 exp + 位运算 2^n** 是端侧激活范本：饱和 [-80,80] 防指数回绕，Cody-Waite 归约保精度，无 FP64 fallback，与 MoE 共用。
5. **W4A8 用 round_away，MoE 用 nearest-even**——两条路径有意的舍入差异；整数 MSD 重建精确，但量化/浮点转换仍舍入。
6. **非有限 middle 在 Down 提交前拒绝**（maxabs 位模式 ≥Inf），workspace 仍可复用。
7. **CHAIN 一次提交跑完所有 K wave**，首尾各一次 sync，内存换提交开销，不支持 NPU reduction。
8. **CPU-only 可验证数值内核**：`test_w4a8_swiglu --cpu` 全几何 bitwise，`test_w4a8_ffn --cpu` scale 边界。

> 衔接：本阶段是 [阶段 03 量化算子 W4A8/W4A4](阶段03-量化算子-W4A8-W4A4.md) 的「激活融合」延伸，也是 [阶段 07 MoE](阶段07-MoE混合专家.md) 单专家的原型。下一步可走向真实 RK3588 硬件 bring-up 与端到端 profiling，或深入 FlatQuant/量化数学专题。