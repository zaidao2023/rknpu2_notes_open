# 阶段 06 · GDN/KDA 门控线性注意力

> 本阶段精读 **GDN（Gated DeltaNet，门控 DeltaNet）**——一条**没有 softmax、用固定大小状态矩阵做递归**的线性注意力路径，对应 Ling / Qwen 等模型里与 MLA 交替出现的「线性注意力层」。
> 对象：[rk_npu_gdn.h](rknpu2_matmul_open/include/rk_npu_gdn.h)、
> [rk_npu_gdn.cpp](rknpu2_matmul_open/src/rk_npu_gdn.cpp)、
> [rk_npu_gdn_prefill.cpp](rknpu2_matmul_open/src/rk_npu_gdn_prefill.cpp)、
> [rk_npu_gdn_device.cpp](rknpu2_matmul_open/src/rk_npu_gdn_device.cpp)、
> 文档 [docs/GDN.md](rknpu2_matmul_open/docs/GDN.md)。
> 与阶段 04/05 的 FP16 softmax 注意力不同，这里用 **TF32 矩阵乘 + FP32 递归状态**，CPU 与 NPU 深度分工。

## 1. 为什么需要线性注意力

阶段 04 的 softmax 注意力要算 `Q·Kᵀ`，复杂度 **O(L²·d)**，KV cache 随长度线性增长。上下文越长，prefill 越慢、缓存越大。线性注意力换一条思路：**不存所有 K/V，而是把它们「累积」进一个固定大小的状态矩阵 `S`**，每来一个 token 就更新一次 `S`，输出只查 `S`。

```
softmax 注意力：  o_t = softmax(q_t · K_{≤t}ᵀ) · V_{≤t}     ← 回看所有历史，O(L²)
线性注意力：      S_t = f(S_{t-1}, k_t, v_t)               ← 固定大小状态，O(L)
                  o_t = S_t · q_t                          ← 只查当前状态
```

- **状态大小与序列长度无关**：`S` 是 `[Dv, Dk]` 矩阵，无论看 100 还是 100000 个 token，状态都是这么大。端侧长上下文的内存/带宽压力骤降。
- **代价**：把历史压进固定矩阵是有损的，表达力弱于 full softmax。所以现代模型（Ling、Qwen3-Next 等）**混合架构**：少数层用 MLA/full attention 保表达力，多数层用线性注意力省成本。阶段 05 提到 Ling 的 MLA 在层 3/7/11/15/19/23，**其余注意力层就是这类门控线性注意力**。

### 1.1 GDN 与 KDA 的关系

本库实现的具体内核是 **scalar-gated DeltaNet（GDN）**：每个 value head 一个**标量**衰减门 `g`。**KDA（Kimi Delta Attention）** 是同一家族的变体，把门控细化到**逐通道（diagonal/channel-wise）**，并在输出端加 gated RMSNorm。两者递归骨架一致（衰减 → delta 修正 → rank-1 更新 → 查询），区别在门的粒度与输出归一化。本阶段以库中真实存在的 GDN 为准；KDA 可理解为「同一套 DeltaNet 引擎 + 更细的门 + 输出 norm」，调用方职责划分也类似（投影、门激活、输出 gated norm 归调用方）。

## 2. DeltaNet 递归数学

每个 value head 维护状态 `S[Dv,Dk]`（`[128,128]`，key 通道连续）。对每个 token，令 `a=exp(g)`（`g≤0` 是对数衰减），算子逐 token 求值（[GDN.md:25-30](rknpu2_matmul_open/docs/GDN.md#L25)）：

```text
S     = a * S                      ← ① 衰减：旧记忆按 exp(g) 遗忘
delta = beta * (v - S @ k)         ← ② delta 规则：用当前 k 预测 v，误差按 beta 修正
S     = S + delta @ transpose(k)   ← ③ rank-1 更新：把修正写回状态
o     = S @ q / sqrt(128)          ← ④ 查询：用 q 读出输出
```

这就是 **DeltaNet** 的核心——不是简单累加 `v@kᵀ`（那是普通线性注意力），而是先用状态**预测** `v`，只把**预测误差** `delta` 写回去（「delta 规则」），避免重复写入已记住的内容，提升记忆容量。`beta∈[0,1]` 是写入强度（sigmoid 后），`g=-∞` 表示完全遗忘（`a=0`）。

**与 softmax 的对照**：softmax 用 `exp(q·k)` 做数据依赖的归一化权重；DeltaNet 用 `exp(g)` 做**逐 token 的标量遗忘** + delta 修正，没有跨 token 的 softmax 归一化，因此可以写成纯矩阵递归。

### 2.1 张量形状与职责划分

当前固定为 C7 配置：**16 个 key head、32 个 value head、key/value 维度都 128**（[internal.h:17](rknpu2_matmul_open/src/rk_npu_gdn_internal.h#L17)）。所有公开张量是连续 FP32，一次调用一条序列：

| 张量 | C-order 形状 | 含义 |
|---|---|---|
| Q/K | `[T,16,128]` | 已 L2 归一化，Q 未预缩放 |
| V/O | `[T,32,128]` | value 与递归输出 |
| g/beta | `[T,32]` | 非正对数衰减 / sigmoid beta |
| 初始/最终状态 | `[32,128,128]` | [value_head, value_channel, key_channel]，key 连续 |

**kernel 只做递归本身**：Q 缩放 `1/sqrt(128)` 在算子内**恰好施加一次**；门激活、Q/K/V 投影、输出 gated normalization 都归调用方（[gdn.h:57-71](rknpu2_matmul_open/include/rk_npu_gdn.h#L57)）。这与阶段 05 MLA「kernel 只做中间一段」的边界哲学一致。

### 2.2 两种 head 映射

32 个 value head 共享 16 个 key head，映射方式二选一（[gdn.h:16-19](rknpu2_matmul_open/include/rk_npu_gdn.h#L16)）：

- `HEAD_GROUPED`：`key_head = value_head / 2`（相邻两个 value head 共用一个 key head，默认）。
- `HEAD_INTERLEAVED`：`key_head = value_head % 16`（交错广播，匹配 llama.cpp `ggml_gated_delta_net` 在 revision `de3ebb93` 的行为）。

映射在 `coefficients`/`predictions` 里用 `kh = grouped ? h/2 : h%HK` 选择（[prefill.cpp:88](rknpu2_matmul_open/src/rk_npu_gdn_prefill.cpp#L88)）。API 遵循 ggml 的算子边界：独立的 output 与 final state 指针，**只返回一个最终状态**，不是逐 token 快照。

## 3. 分块并行：把串行递归改写成矩阵乘（本阶段核心）

逐 token 递归是**严格串行**的（`S_t` 依赖 `S_{t-1}`），无法喂饱 NPU 的矩阵乘阵列。GDN 的关键工程是 **chunkwise 并行**：把序列切成 `chunk_size`（16/32/64/128，默认 64）个 token 一块，**块内用矩阵乘并行算完，块间只串行传递一个状态矩阵 `S`**。

```
块间串行：  S ──chunk0──► S ──chunk1──► S ──chunk2──► ... ──► final_state
块内并行：  一个 chunk 的 C 个 token 一次性用 GEMM + 三角求解算完
```

块内把一个 chunk 的递归展开成几个标准线性代数步骤（[run_with_producer 块循环, prefill.cpp:404-427](rknpu2_matmul_open/src/rk_npu_gdn_prefill.cpp#L404)）：

| 步骤 | 函数 | 做什么 | 执行者 |
|---|---|---|---|
| **Gram** | `grams.run()` | `K @ [Kᵀ, Qᵀ]` → `[K·Kᵀ, K·Qᵀ]`（C×2C），块内 token 两两内积 | NPU TF32 |
| **coefficients** | `coefficients()` | 由 g 构造衰减系数、单位下三角矩阵 `L`（含 beta）、状态更新权重 `b2` | CPU NEON |
| **predict** | `predictions[block].run()` | `S @ [Kᵀ, Qᵀ]` → 旧状态对块内 k/q 的预测 `p1`（D×2C） | NPU TF32 |
| **solve** | `solve()` | 解单位下三角系统 `L·delta = beta*(v - 预测)`，得块内修正增量 `delta` | CPU NEON |
| **update** | `update*.run()` | `delta @ b2` → 状态增量（D×D）+ 块输出分量；DPU 把增量按衰减门并入 `S` | NPU TF32 + FP32 DPU |
| **collect** | `collect()` | 块输出 = 新增分量 + 旧状态预测分量 × prefix 衰减 | CPU NEON |

**为什么需要三角求解**：块内 token 互相影响（token t 的 delta 会改变 token t+1 看到的状态），展开后是一个**单位下三角线性系统** `L·x = rhs`。CPU 用前代法（forward substitution）逐行解（[solve, prefill.cpp:210-219](rknpu2_matmul_open/src/rk_npu_gdn_prefill.cpp#L210)）：

```cpp
for (int t = 0; t < valid; ++t) {
    acc = strip[t];                       // rhs 第 t 行
    for (int j = 0; j < t; ++j)
        acc -= strip[j] * L[t*C + j];     // 减去已解出的前 j 行贡献
    strip[t] = acc;                       // 解出第 t 行
}
```

这是「块内并行 GEMM + 块内串行三角解 + 块间串行状态」的三层结构，把 O(L) 串行递归里**可并行的部分**尽量交给 NPU 矩阵乘。

## 4. CPU / NPU 分工

GDN 是本书里 **CPU 参与最深**的内核。分工原则：**矩阵乘给 NPU，逐元素/三角/系数给 CPU**（[GDN.md:3-8](rknpu2_matmul_open/docs/GDN.md#L3)）。

```
CPU（NEON，1..4 线程）                    NPU（TF32 GEMM + FP32 DPU）
─────────────────────────                ──────────────────────────
Conv / SiLU / Q-K L2 归一化               Gram：K@[Kᵀ,Qᵀ]
衰减系数 alpha/gamma/prefix               predict：S@[Kᵀ,Qᵀ]
单位下三角 L 构造                          update：delta@b2（状态增量+块输出）
三角求解 delta                            FP32 DPU：把增量按门并入 S
collect 块输出                            
状态 import/export（canonical↔native）    
```

- **NPU 只做「大矩阵乘」**：Gram、predict、update 三类 GEMM 用 TF32（见 §6），状态合并用 FP32 DPU 逐元素加/乘（[dpu(), device.cpp:96](rknpu2_matmul_open/src/rk_npu_gdn_device.cpp#L96)）。
- **CPU 做「不规则/串行」部分**：三角求解、衰减系数、Conv/SiLU/L2、状态布局转换。这些不适合 NPU 阵列，用 A76 NEON 反而高效。
- **CPU worker 池**：`Workers`（[gdn.cpp:8-44](rknpu2_matmul_open/src/rk_npu_gdn.cpp#L8)）持久化线程，`run()` 用 epoch + 条件变量唤醒，调用线程也参与 `job(0)`，AArch64 用 `yield` 自旋等待。**worker 继承调用方 affinity，不改调用线程的 affinity**。

## 5. 一次调用的时序（run_with_producer）

`Prefill::run_with_producer`（[prefill.cpp:382](rknpu2_matmul_open/src/rk_npu_gdn_prefill.cpp#L382)）是核心循环：

```
 CPU/NPU                                   DDR / 状态
  │ ① handoff：state canonical→native（si 布局），TO_DEVICE
  │ ② produce/pack_grams：写 native A=K、B=[Kᵀ,Qᵀ]（含 TF32 残差）
  │    ga/b1 TO_DEVICE
  │ ③ grams.run() ──NPU──► gc=[K·Kᵀ, K·Qᵀ]，FROM_DEVICE
  │ ④ for each chunk block:
  │     coefficients()  CPU 构造 L/b2/gate ──► b2/gate TO_DEVICE
  │     predictions[block].run() ──NPU──► p1=S@[Kᵀ,Qᵀ]，FROM_DEVICE
  │     solve()         CPU 三角解 delta ──► a2 TO_DEVICE
  │     update*.run()   ──NPU GEMM+DPU──► 增量并入 S（device 上）
  │     collect()       CPU 块输出 ──► output[token,head,:]
  │ ⑤ handoff：state FROM_DEVICE，native→canonical × state_scale
  ▼   → output[T,32,128] + final_state[32,128,128]
```

**状态常驻 device**：chunk 之间 `S` 不回 CPU，直接在 NPU buffer 上被 DPU 更新（[prefill.cpp:18-20 注释](rknpu2_matmul_open/src/rk_npu_gdn_prefill.cpp#L18)）。只有首尾各做一次 canonical↔native 转换。`update` 链按 `scale_update` 选四种变体之一（[prefill.cpp:420](rknpu2_matmul_open/src/rk_npu_gdn_prefill.cpp#L420)）：`add_only`（纯加）、`single_pass`（单乘）、`all_scale`（双乘）、`grouped`（按 head 分组混合）——避免对不需要缩放的 head 做多余 DPU pass。

### 5.1 状态标量 rebasing（数值稳定关键）

朴素做法每步 `S = a*S` 要反复衰减整个矩阵。GDN 改为**每 head 一个标量 `state_scale[h]`**，native buffer 存 `Z`，真实状态 `S = state_scale[h] * Z`（[prefill.cpp:18-21](rknpu2_matmul_open/src/rk_npu_gdn_prefill.cpp#L18)）。这样衰减只是改一个标量，导出时再乘回。

但标量会越乘越小（`gamma *= alpha`），可能下溢。`coefficients` 用**精确 2 的幂 rebasing**把标量拉回安全区，同时保证三角求解的 inverse 权重不超过 65536（[prefill.cpp:106-120](rknpu2_matmul_open/src/rk_npu_gdn_prefill.cpp#L106)）：

```cpp
if (next_scale < 0x1p-16f) {           // 太小：放大 2^14，补偿因子 2^-14
    if (next_scale > 0 && next_scale*0x1p14f >= 0x1p-16f) {
        next_scale *= 0x1p14f; scale_factor = 0x1p-14f;
    } else { scale_factor = next_scale; next_scale = 1.f; }
}
```

补偿因子 `scale_factor` 拆成 FP16 high/low 两部分喂给 DPU（`gate_hi/gate_lo`），用两次乘加恢复精度。这是「**用标量代替矩阵衰减 + 2 的幂重定基 + FP16 双字补偿**」的组合数值技巧。

## 6. TF32 与 compensated TF32

NPU 乘法器实测会**截断 13 位低有效位**（TF32 语义）。FP32 输入容器保留全部位，但乘积只有 TF32 精度（[GDN.md:121-124](rknpu2_matmul_open/docs/GDN.md#L121)）。两种精度模式（[gdn.h:11-15](rknpu2_matmul_open/include/rk_npu_gdn.h#L11)）：

- **`RK_NPU_GDN_TF32`（普通）**：每个逻辑 GEMM 一次 TF32 乘积。有数值漂移，测试容差 `4e-3` 相对 L2。
- **`RK_NPU_GDN_COMPENSATED_TF32`（补偿）**：把输入拆成 high（截断后）+ residual（被截掉的低位），做 **high×high、high×residual、residual×high 三次乘积**再 FP32 求和，逼近 FP32 精度。容差 `1e-4`。

补偿在 `product()` 里展开成 5 个 task（[prefill.cpp:31-44](rknpu2_matmul_open/src/rk_npu_gdn_prefill.cpp#L31)）：

```cpp
add(gemm(m,n,k, a,  b,  out),     13);   // high × high
if (split) {
    add(gemm(m,n,k, a,  bl, scratch),13); // high × residual
    add(dpu (m,n, out, scratch, out),24); // FP32 累加
    add(gemm(m,n,k, al, b,  scratch),13); // residual × high
    add(dpu (m,n, out, scratch, out),24); // FP32 累加
}
```

`store_native<split>`（[cpu.h:71-78](rknpu2_matmul_open/src/rk_npu_gdn_cpu.h#L71)）用位掩码 `0xffffe000` 取 high，`value-high` 得 residual。**两种模式都不缩小状态存储**（状态始终 FP32）。代价是补偿模式 task 数 ×5，触发任务上限（见 §8）。

## 7. 融合 CPU 输入生产者（run_projected）

`rk_npu_gdn_run_projected`（[gdn.h:85](rknpu2_matmul_open/include/rk_npu_gdn.h#L85)）把 Q/K/V 换成**投影后的 QKV + K4 Conv 参数**，在 CPU 侧 fused 完成 Conv→SiLU→L2，**直接写 NPU native 输入**，不落地完整 Conv 输出或归一化 Q/K 中间张量：

| 张量 | 形状 | 说明 |
|---|---|---|
| projected QKV | `[T,8192]` | 每 token Q2048 + K2048 + V4096 |
| Conv weights | `[8192,4]` | oldest→current 4 个 tap，无 bias |
| history/final | `[8192,3]` | 原始投影输入，oldest first（K4 需 3 个历史） |

`produce_native`（[cpu.h:79-110](rknpu2_matmul_open/src/rk_npu_gdn_cpu.h#L79)）每 token：`conv_silu` 算 Q/K（[cpu.h:56](rknpu2_matmul_open/src/rk_npu_gdn_cpu.h#L56)）→ `normalize` L2（eps=1e-6，[cpu.h:42](rknpu2_matmul_open/src/rk_npu_gdn_cpu.h#L42)）→ 写 native A=K、B=[Kᵀ, scaled Qᵀ]；V 保持 token-major。Conv history 按真实 token 数推进，用**原始投影输入**（不是 Conv 输出）。

- `run_projected_strided`（[gdn.h:93](rknpu2_matmul_open/include/rk_npu_gdn.h#L93)）接受 token stride（≥8192），只读每行前 8192 个元素——runtime 可保留 token-major 的 QKV/Z/a/b 合并投影输出，**不必把 QKV 拷进第二个张量**。
- `final_history` 可等于 `history`，`final_state` 可等于 `initial_state`（in-place）。**失败时 history/state 保持不变**，递归成功后才导出。导出后可交给已有 CPU decode 实现，无需保留 NPU workspace。

## 8. 寄存器链、多核与限制

`Chain`（[device.cpp:10-42](rknpu2_matmul_open/src/rk_npu_gdn_device.cpp#L10)）把每核的 regcmd body 写成 PC 链 + `rknpu_task` 描述符，`do_submit_multicore` 一次提交。`gemm()` 复用共享浮点后端 `float_native_regs(...TF32)`（[device.cpp:43](rknpu2_matmul_open/src/rk_npu_gdn_device.cpp#L43)），`dpu()` 手写 FP32 逐元素加/乘寄存器（[device.cpp:96](rknpu2_matmul_open/src/rk_npu_gdn_device.cpp#L96)）。`GroupedChain`（[device.cpp:65](rknpu2_matmul_open/src/rk_npu_gdn_device.cpp#L65)）按 `scale_update` 在运行时**重排 task 原型**，每核选 add/single/high+low 变体，重写 PC 跳转——这是阶段 02「PC 链 + 描述符」机制的实战。

**多核按 value head 切分**：`cores=popcount(core_mask)`，每核分 `HV/cores` 个 head（余数前几核多一个，[prefill.cpp:289](rknpu2_matmul_open/src/rk_npu_gdn_prefill.cpp#L289)）。掩码支持 1/2/4（单核）、3（双核）、7（三核）。

**限制**（[GDN.md:179-188](rknpu2_matmul_open/docs/GDN.md#L179)、[validate, gdn.cpp:45-55](rknpu2_matmul_open/src/rk_npu_gdn.cpp#L45)）：

- 一条序列、标量门、Hk16/Hv32、Dk128/Dv128；窗口 1..2048 token；chunk 16/32/64/128。
- **Gram 链 ≤4095 task**：`ceil(T/chunk)*HK*products ≤ 4095`（products 普通=1、补偿=5）。所以补偿 chunk16 ≤816 token、chunk32 ≤1632；chunk64/128 与普通 TF32 支持满 2048。
- CPU 线程 1..4，NPU 掩码 1/2/4/3/7；调用方控制时钟/affinity/调度，无隐藏调优。
- **面向 prefill 优化**；单 token decode 仍是独立 CPU 操作（状态小，CPU 递归更划算）。
- 普通 TF32 有漂移；补偿模式按严格 CPU fixture 容差校验。整模型/PPL 验证归 runtime 集成，组件计时不等于模型吞吐。

## 9. 动手：WSL2 CPU-only 契约

`test_gdn` 无参数只跑 `metadata()`（纯 sizing + C ABI 契约，不开设备，[test_gdn.cpp:67](rknpu2_matmul_open/tests/test_gdn.cpp#L67)、[main:181](rknpu2_matmul_open/tests/test_gdn.cpp#L181)）。本环境已验证通过：

```bash
# WSL2（conda cxx 环境 + 用户态 cmake，脚本文件模式）
cmake --build build-host --target test_gdn test_gdn_static -j16
./build-host/test_gdn          # PASS metadata and C ABI shape contract
ctest --test-dir build-host -R gdn --output-on-failure   # gdn_cpu / gdn_static_cpu 均 Passed
```

`metadata()` 关键断言（印证本阶段形状）：

- `state_bytes == 2097152`（= 32×128×128×4，**固定 2 MiB 状态，与 T 无关**——线性注意力的核心收益）。
- `projected_bytes == 128*8192*4`、`conv_history_bytes == 8192*3*4`。
- `tokens=0` 或 `key_dim=64` → `ERR_PARAM`（固定形状）。
- `prepare(nullptr,...)` → `ERR_PARAM` 且 out 置空。
- **补偿 + chunk16 + T2048** → `ERR_PARAM`（超 4095 task：`ceil(2048/16)*16*5 = 6400 > 4095`）。

`--device` 才需要真机：独立 FP64 递归 oracle（[reference, test_gdn.cpp:30](rknpu2_matmul_open/tests/test_gdn.cpp#L30)）、两种 head 映射、两种精度、各核掩码、CPU1..4、replay、in-place state/history、BUSY、retained IOMMU domain。2026-10-18 板端集成通过 142 项逐位对照（52 归一化 + 90 真实 Conv 权重/trace）。

## 10. 本阶段要点

1. **线性注意力 = 固定大小状态递归**：`S[Dv,Dk]` 累积历史，O(L) 复杂度、状态与长度无关（2 MiB），端侧长上下文内存/带宽收益巨大；代价是有损，故与 MLA 混合使用。
2. **DeltaNet 的 delta 规则**：先 `S@k` 预测 v，只把误差 `beta*(v-预测)` 写回（rank-1 更新），避免重复记忆，优于朴素累加。
3. **chunkwise 三层并行**：块内 GEMM 并行 + 块内单位下三角求解（CPU 前代）+ 块间串行传状态——把串行递归里可并行的部分交给 NPU。
4. **CPU/NPU 深度分工**：NPU 做 Gram/predict/update 三类 TF32 GEMM + FP32 DPU 状态合并；CPU 做 Conv/SiLU/L2、衰减系数、三角解、collect、状态布局转换。
5. **数值技巧**：TF32 截断 13 位 → compensated 三乘积补偿；状态用每 head 标量 `state_scale` 代替矩阵衰减 + 2 的幂 rebasing + FP16 high/low 双字补偿。
6. **工程模式延续**：持久 CPU worker 池（继承 affinity）、Chain/GroupedChain 复用阶段 02 PC 链 + 描述符、多核按 value head 切分、4095 task 上限、不可变 workspace 跨层复用、in-place 失败保状态。
7. **GDN vs KDA**：本库实现 scalar-gated GDN；KDA 是同家族逐通道门 + 输出 gated RMSNorm 变体，递归骨架一致。

**与阶段 04/05 的联系**：阶段 04 GQA「少存几份 KV」、阶段 05 MLA「把 KV 压成一份 latent」都还在 softmax 注意力框架内（O(L²) 计算、KV 随长度增长）；GDN 则**跳出 softmax**，用固定状态矩阵把计算和存储都降到 O(L)。三者构成现代混合架构的注意力工具箱：MLA 层保表达力，GDN/KDA 层省成本。数值上 GDN 用 TF32/FP32（状态要长期累积，精度敏感），而 softmax 注意力用 FP16（单次归一化，容差宽松）。

**下一步可选**：融合 FFN（W4A8 + SwiGLU，端侧 MLP 主力）、MoE（专家路由 + 稀疏激活）、真机 RK3588 bring-up 与端到端 profiling。