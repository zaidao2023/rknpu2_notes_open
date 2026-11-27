# 阶段 10 · DCOMP 压缩编解码与融合算子

> 前面九个阶段讲的是「GEMM 本身」；本阶段补上端侧部署的两块拼图：**① DCOMP——权重的无损熵编码压缩与未校准 RTN 量化**（把权重压得更小、按目标比特率打包）；**② 融合算子——把激活/归一化下沉进 NPU 寄存器链**（Add+RMSNorm、matmul+GELU），省掉 kernel 启动与中间张量落地。
> 对象：[rk_npu_dcomp.cpp](rknpu2_matmul_open/src/rk_npu_dcomp.cpp)/[rk_npu_dcomp.h](rknpu2_matmul_open/src/rk_npu_dcomp.h)、
> [rk_npu_add_rmsnorm_f16.cpp](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_f16.cpp)/[头文件](rknpu2_matmul_open/include/rk_npu_add_rmsnorm_f16.h)/[寄存器模板](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_templates.inc)、
> [rk_npu_mm_gelu.cpp](rknpu2_matmul_open/src/rk_npu_mm_gelu.cpp)/[头文件](rknpu2_matmul_open/include/rk_npu_mm_gelu.h)。

## 1. 两个主题的分工

| | DCOMP | 融合算子 |
|---|---|---|
| 解决什么 | 权重**太大**——无损压缩 + 按目标比特率量化 | 激活/归一化**太碎**——多个小算子串成一次提交 |
| 手段 | 逐 lane 直方图 + 模态残差 + 变长前缀码 | 复用 GEMM 后端 / 预录寄存器链 + 改地址提交 |
| 收益 | 同精度下更低的 bits-per-weight（bpw） | 少 kernel 启动、少中间张量写回、少 cache sync |
| 代价 | 解码开销、需满足 payload budget | 受限形状/受限数据布局、首次录制成本高 |

一句话：**DCOMP 管「权重体积」，融合算子管「算子开销」**，两者都是端侧把模型塞进有限内存/算力预算的关键手段。

## 2. DCOMP 编解码：逐 lane 的变长熵编码

### 2.1 输入不是逻辑权重，而是 native 布局

DCOMP 处理的不是逻辑行主序 `B[K,N]`，而是**已 padding 成 32 对齐的 native 布局** INT8 张量（[rk_npu_dcomp.h:15](rknpu2_matmul_open/src/rk_npu_dcomp.h#L15)）。它把整块张量按 **16 条 lane** 切分，每条 lane 独立统计分布、独立编码——因为不同 lane 的数值分布可能天差地别，共享一个码本会互相拖累。

lane 的下标映射（[dcomp.cpp:19-30](rknpu2_matmul_open/src/rk_npu_dcomp.cpp#L19)）：

```
lane = parity*8 + quad，parity∈{0,1}, quad∈{0..7}
每条 lane 遍历 (nb, kb, half, group)，落点 base+j  ← native N32/K32 交错布局
```

`each_lane` 精确地把「逻辑上属于同一 lane」的元素挑出来，这是后面直方图统计的前提。

### 2.2 编码：找模态 → 残差 → 8 种变长码

编码主流程（[dcomp.cpp:48-98](rknpu2_matmul_open/src/rk_npu_dcomp.cpp#L48)）逐 lane 进行：

1. **统计直方图**：`hist[b]` = 字节 b 在该 lane 的出现次数（:52-54）。
2. **找模态 modal**：出现最多的字节（:55）。所有残差都相对它计算，让绝大多数残差很小。
3. **残差的宽度直方图**：对每个字节算残差 `r = b - modal`，取无符号幅度 `mag` 与位宽 `w=width(mag)`（:17-18、:57-58），统计 `whist[w]`（8 个宽度桶）。
4. **排序码本**：把 8 个宽度按频次降序排成 `book`，并记 `inverse` 反查表（:59-66）。常见宽度拿短码。
5. **8 种前缀码**：`patterns[]`/`lengths[]`（[:10-11](rknpu2_matmul_open/src/rk_npu_dcomp.cpp#L10)）：

   ```
   patterns = {0, 1, 7, 3, 6, 10, 18, 2}
   lengths  = {2, 2, 3, 3, 3, 4, 5, 5}      ← 码字前缀长度
   ```

   越常见的宽度，分配的前缀越短（2~5 位）。
6. **符号编码**：对字节 b，定宽 w → idx → 前缀，拼上符号位和幅度的低位（:82-90）：

   ```
   symbol[b] = patterns[idx] | ((r>=128)<<prefix) | ((mag&((1<<(w-1))-1)) << (prefix+1))
   nbits[b]  = prefix + 1 + (w>1 ? w-1 : 0)
   ```

7. **写头部 + 位流**：`dst[1]=modal`、`dst[4+i/2]` 存 book（每字节两个 nibble），随后按 `put()` 逐位写入变长码（:91-95）。位打包 `put`（:31-39）处理跨字节的位偏移。

每条 lane 记录 `amounts[lane] = blocks-1`（payload 的 16 字节块数减一），供解码定位（:70-73）。

### 2.3 解码：4096 项前缀匹配表

解码（[dcomp.cpp:100-167](rknpu2_matmul_open/src/rk_npu_dcomp.cpp#L100)）先重建码本，再建一张 **4096 项的查找表** `table[bits]`（:126-138）：对每个可能的 12 位前缀，尝试匹配 8 个 pattern，命中即反推出 width/sign/mag/residual，得到 `value = residual + modal` 与码长。之后读位流时按当前位偏移取 12 位查表（:154），O(1) 还原每个字节。

**安全校验**很密：`amounts` 越界、`src[0]!=0`、book 非排列、前缀不匹配、位流溢出全部返回 PARAM（:108-137）。这是解码器面对不可信数据的标准防御。

### 2.4 为什么能压：INT4 权重天然稀疏集中

INT4 权重（打包成 INT8 native）通常高度集中在少数几个值附近——**模态占绝大多数，长尾极少**。变长码给模态附近短码、给长尾长码，等价于按分布做熵编码，逼近 `H(分布)` 的下限。实测在 6.5 bpw 目标下 roundtrip 仍**逐字节精确**（[test_dcomp_codec.cpp:138](rknpu2_matmul_open/tests/test_dcomp_codec.cpp#L138)）。

> `count_only` 模式（[:76](rknpu2_matmul_open/src/rk_npu_dcomp.cpp#L76)）只算 payload 大小不写数据，供量化搜索时快速评估 bpw。

## 3. 未校准 FP32 权重量化：按目标 bpw 二分搜索

[dcomp_quantize_f32](rknpu2_matmul_open/src/rk_npu_dcomp.cpp#L169) 做的是**逐输出通道的 RTN（Round-To-Nearest）+ 有界搜索**：

1. **逐通道 maxabs**：`maxabs[n] = max_k |w[k,n]|`（:174-179）。
2. **候选评估 evaluate(limit)**（:185-219）：给定整数上限 `limit`，每通道 scale = `maxabs[n]/limit`，码字 `q = clamp(nearest_even(w/s), ±limit)`；累计误差平方 `Σ(w - s·q)²`；把候选码打包成 native，用 `dcomp_encode(count_only)` 估算实际 payload，换算 **bpw = bytes·8/(K·N)**。
3. **二分搜索**（:222-231）：码率非严格单调，故以 `target` 为目标二分 `limit∈[1,127]`，再在邻域 `±2` 内逐个评估，取**满足 bpw≤target 且误差最小**的 `limit`（:232-238）。
4. 返回该 limit 下的码字与 scale。

关键取舍：`limit` 越大 → scale 越细 → 量化误差越小，但码字分布更散 → 压缩率越低 → bpw 越高。搜索就是在这条**误差-vs-码率**曲线上找满足目标比特率的点。注释明确：这是**有界启发式搜索，不保证最优/可行性证明，但所有被接受的码率是精确的**（:220-221）。

```cpp
// dcomp.cpp:190-198  逐通道 RTN
candidate_scales[n] = maxabs[n]==0 ? 1.f : std::max(maxabs[n]/limit, FLT_MIN);
const float z = std::max(-float(limit), std::min(float(limit), w[i]/s));
candidate[i] = int8_t(nearest_even(z));        // 确定性最近偶数，与调用方舍入模式无关
const double e = double(w[i]) - double(s)*candidate[i];
result.error += e*e;
```

`nearest_even`（:41-45）刻意绕开调用方的 FP 舍入模式，保证码字稳定。

## 4. 融合算子：为什么要把小算子塞进 NPU

Transformer block 里除 GEMM 外还有一串逐元素/归约小算子：残差加、RMSNorm、GELU。若每个都单独作为内核提交，代价是：

- **kernel 启动/提交开销**：每次 IOCTL + PC chain 切换；
- **中间张量落地**：激活写回内存再读出，吃满带宽；
- **cache sync**：CPU↔设备来回同步。

融合的核心思路：**把这些小算子合并进同一个提交里**，最好复用已经在跑的 GEMM 数据流。本库给出两种范式：

| 范式 | 代表 | 做法 |
|---|---|---|
| **模板预录** | Add+RMSNorm | 把整段寄存器微程序**离线录制**成模板，运行时只改 DMA 地址 |
| **寄存器打补丁** | matmul+GELU | 复用现成 FP16 GEMM 任务体，**patch 其 DPU 尾声寄存器**加上 bias+激活 |

## 5. Add + RMSNorm 融合：预录寄存器链

### 5.1 数学

一次调用同时产出两路（[rk_npu_add_rmsnorm_f16.h:43-50](rknpu2_matmul_open/include/rk_npu_add_rmsnorm_f16.h#L43)）：

```
residual_out = x + residual                              （FP16，逐元素残差加）
mean_sq      = (1/D)·Σ_d x[m,d]²                         （FP32 归约）
norm_out     = x · gamma / sqrt(mean_sq + eps)           （FP16 输出）
```

`eps` 固定 `1e-5`（[config_init:214](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_f16.cpp#L214)），`gamma[D]` 创建时拷进不可变 plan。物理布局为 `(D/8, M, 8)` FP16（[:30](rknpu2_matmul_open/include/rk_npu_add_rmsnorm_f16.h#L30)）。

### 5.2 模板：把最难的一段预先算好

真正难的加法-平方-求和-开根-缩放微程序**不在 C++ 里**，而在 [rk_npu_add_rmsnorm_templates.inc](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_templates.inc) 里——一长串预录的 `uint64_t` regcmd（每条是一个 `E(target, reg, value)` qword）：

```c
/* Fixed-shape Add + RMSNorm register templates for M=1/128, D=4096. */
static constexpr uint64_t k_m1_d4096_task_0[] = {
    0x10010000000e4004ULL,
    0x20010000000e5004ULL,
    ...
};
```

运行时只做三件事（[rk_npu_add_rmsnorm_f16_run:267-304](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_f16.cpp#L267)）：

1. **校验形状**：`(M,D,eps)` 必须命中模板（只验证过 `M=1/128, D=4096, eps=1e-5`，[:62-65](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_f16.cpp#L62)）；
2. **改地址**：把 4 个张量（x/residual/residual_out/norm_out）与 gamma 的 DMA 基址 patch 进模板（[:283-297](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_f16.cpp#L283)）；
3. **提交**：`do_submit` 整条 PC chain（[:299-301](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_f16.cpp#L299)）。

这是一种**「录制-回放」范式**：开发期人工/工具把难调的寄存器序列固化，部署期零思考成本。

### 5.3 权重缓冲与内部缓冲

[write_weights:105-149](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_f16.cpp#L105) 把三类东西放进 weight 缓冲：

- `gamma`（用户传入，拷贝）；
- **广播常数 1.0**（`0x3c00` FP16，[:145](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_f16.cpp#L145)）；
- **求和初值 1.0**（`0x3f80` FP32，[:147](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_f16.cpp#L147)）。

识别它们靠扫描模板里 RDMA/CNA 的基址寄存器（:110-128），再按旧基址定位偏移。`internal` 缓冲（NON_CACHEABLE）装 FP32 求和中间量。PC chain 链接由 [build_plan:151-204](rknpu2_matmul_open/src/rk_npu_add_rmsnorm_f16.cpp#L151) 拼接，最后一条任务尾部用 NOP 收尾。

## 6. matmul + GELU 融合：给 GEMM 尾声打补丁

### 6.1 数学

GELU 用 tanh 近似（[rk_npu_mm_gelu.cpp:37](rknpu2_matmul_open/src/rk_npu_mm_gelu.cpp#L37)）：

```
GELU(x) = 0.5·x·(1 + tanh(0.7978845608·(x + 0.044715·x³)))
```

其中 `0.7978845608 ≈ √(2/π)`。

### 6.2 复用 GEMM + patch DPU 尾声

[rk_npu_mm_gelu_prepare:72-209](rknpu2_matmul_open/src/rk_npu_mm_gelu.cpp#L72) 先用现成的 FP16 matmul 后端生成基础任务体：

```cpp
// mm_gelu.cpp:110  复用 FP16 batch GEMM 的寄存器体
check(detail::emit_f16_batch_tasks(domain, 1, &cfg, &p.input, &placeholder, &p.output, source));
```

然后对每个任务体的 **DPU 尾声寄存器**逐一打补丁，加上 bias 与 GELU：

- 设置输出格式、bias/scale 配置、cube 通道等（:133-144）；
- 用一组魔数寄存器（`0x4108..0x412c`）开启 LUT 采样路径（:145-151）；
- 追加一段 **RDMA 描述符**，把 FP32 bias 从 `p.bias.dma_addr + n0*4` 读进来（:152-171）。

**LUT 重载**：每个核的第一个任务前插入 `lut()` 表（:175-176），因为其它操作/电源管理可能改变 LUT 状态。

### 6.3 tanh LUT 的构造与量化

[lut():31-45](rknpu2_matmul_open/src/rk_npu_mm_gelu.cpp#L31) 预计算整张表：

```cpp
for (bank = 0; bank < 2; ++bank) {
  for (i = 0; i <= 512; ++i) {
    const double x = double(i + (bank ? 0 : -512)) / 128.;       // 覆盖 [-4,4]，步长 1/128
    const double y = .5*x*(1.+std::tanh(.7978845608*(x+.044715*x*x*x)));
    int code = clamp(int(nearbyint(y*8192.)), -32768, 32767);   // Q13 量化
    if (!bank && !i) code = 0;                                   // 负端起点归零
    result.push_back(E(T_DPU, 0x4104, uint32_t(code)));
  }
}
```

- **采样区间 [-4,4]**，步长 `1/128`，两 bank 拼起来 1025 点；
- **Q13 定点**：乘 8192 后四舍五入到 int16（`view.scale = 1/8192` 反量化，[:251](rknpu2_matmul_open/src/rk_npu_mm_gelu.cpp#L251)）；
- **分段线性**：[-4,4] 内用 LUT 线性插值，正尾外推为恒等（`y≈x`）、负尾截断为零（GELU 的真实渐近行为）；
- **FP32 处理/输出**：为保零码与大幅值尾部，处理与输出都用 FP32，而不是 FP16（[mm_gelu.h:21-22](rknpu2_matmul_open/include/rk_npu_mm_gelu.h#L21)）。

### 6.4 借用视图：调用方直接收 native 数据

run 成功后返回一个 **borrowed view**（[:245-252](rknpu2_matmul_open/src/rk_npu_mm_gelu.cpp#L245)），逻辑 `C[r,c] = data[(r/8)·8·cols + (c/4·8+r%8)·4+c%4] · scale`。不额外分配/拷贝，调用方按需把这块 native 数据收集成自己的 FP16/F32 张量。约束是 workspace 不可重入，且 run 与消费必须串行。

## 7. 三种融合范式的对照

| 范式 | 谁负责「算」 | 运行时开销 | 代表 | 适用 |
|---|---|---|---|---|
| 数据流内核 | 通用 CPU/NEON 内核 | 低 | 阶段 08 融合 FFN 的 SwiGLU epilogue | 规整、可并行的逐元素/归约 |
| 寄存器打补丁 | NPU 单元（DPU/RDMA） | 中（patch + 提交） | matmul+GELU | 想复用现成 GEMM 体 |
| 模板预录回放 | 预录 PC chain | 极低（仅改地址） | Add+RMSNorm | 固定形状、难手写的微程序 |

三者共同点：**把「多趟提交 + 中间落地」压成「一趟提交 + 零中间张量」**。区别在「算的逻辑放在哪」——软件内核、补丁、还是录制好的死程序。

## 8. WSL2 CPU-only 验证

```bash
# 脚本：H:\work\deploy_model\build_dcomp_wsl.sh
cmake --build build-host --target test_dcomp_codec test_mm_gelu -j16
./build-host/test_dcomp_codec        # 纯 CPU：编解码 roundtrip
./build-host/test_mm_gelu --cpu      # CPU-only 参数契约
ctest --test-dir build-host -R "dcomp_codec|mm_gelu_cpu" --output-on-failure
```

实测输出（WSL2 Ubuntu-20.04，conda GCC 16）：

```
PASS codec: 96 full-byte roundtrips, malformed streams, RTN validation
GELU CPU contract PASS
100% tests passed, 0 tests failed out of 2
```

- **test_dcomp_codec**（[main:27-138](rknpu2_matmul_open/tests/test_dcomp_codec.cpp#L27)）：纯 CPU，**96 组全字节 roundtrip**（encode→decode 逐字节相等）、畸形码流拒绝、RTN 量化验证（含非法 target、NaN 权重拒绝）。这是 DCOMP 完整性的核心证据。
- **test_mm_gelu --cpu**（[main:138-151](rknpu2_matmul_open/tests/test_mm_gelu.cpp#L138)）：只跑参数契约（`prepare(nullptr,...)`/`run(nullptr,...)` 返回 PARAM）。GELU 的**数值验证需真机**（tanh LUT 的实际误差需 DPU 硬件执行）。
- **Add+RMSNorm 无 CPU-only 模式**：[test_add_rmsnorm_f16.cpp:38](rknpu2_matmul_open/tests/test_add_rmsnorm_f16.cpp#L38) 直接 `rk_npu_open`，其寄存器链必须在真实设备上跑；CPU 侧只能读模板/规划结构，无法复算。

## 9. 关键要点

1. **DCOMP = 逐 lane 变长熵编码**：直方图→模态→残差→8 种前缀码，常见值短码、长尾长码，逼近分布熵；16 lane 独立适配不同分布。
2. **解码 O(1)**：4096 项前缀匹配表把变长解码降到查表，配密集的安全校验。
3. **未校准量化**：逐通道 RTN + 在 `limit` 上有界二分搜索，取满足目标 bpw 且误差最小的点；码率非单调故用邻域细化。
4. **融合 = 省提交/省落地**：三种范式（数据流内核 / 寄存器补丁 / 模板预录）本质都是「一趟提交 + 零中间张量」。
5. **Add+RMSNorm 是录制-回放**：难微程序离线固化为模板，运行时只改 DMA 地址——代价是只支持已验证的固定形状（M=1/128, D=4096）。
6. **matmul+GELU 是补丁复用**：拿现成 FP16 GEMM 任务体，patch DPU 尾声加 bias + tanh-GELU LUT；LUT 用 [-4,4] 采样 + Q13 定点 + 分段线性 + FP32 输出保尾。
7. **CPU-only 边界清晰**：DCOMP 可全量验证（96 roundtrip），GELU 仅参数契约，Add+RMSNorm 必须真机——三者分别对应「纯算法」「参数校验」「寄存器硬件」三类可移植性。

> 衔接：本阶段补齐了[阶段 03 量化算子](阶段03-量化算子-W4A8-W4A4.md)之外的**权重压缩**维度，以及[阶段 08 融合 FFN](阶段08-融合FFN-W4A8-SwiGLU.md)之外**非 matmul 融合**维度。下一步可走向 RK3588 真机 bring-up（把 DCOMP/GELU/Add+RMSNorm 的数值与 profiling 跑通），或继续扩展（KN-plan 底座 / 端到端拼一个真实 LLaMA 层）。