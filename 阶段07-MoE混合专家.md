# 阶段 07 · MoE 混合专家

> 本阶段精读 **MoE（Mixture of Experts，混合专家）**——把 FFN 拆成多个「专家」，每个 token 只路由到其中 top-k 个，**参数量大但每 token 激活少**。
> 对象：[rk_npu_moe_w8.h](rknpu2_matmul_open/include/rk_npu_moe_w8.h)、
> [rk_npu_moe_w8.cpp](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp)、
> [rk_npu_moe_cpu.cpp](rknpu2_matmul_open/src/rk_npu_moe_cpu.cpp)、
> 文档 [docs/MOE.md](rknpu2_matmul_open/docs/MOE.md)。
> 本库实现 **路由 W8A8 SwiGLU 专家 + 可选共享专家**，router 在外部，**NPU gather 是默认且唯一的 dispatch**。难点不在 GEMM，而在「把稀疏路由调度成稠密批量 GEMM」。

## 1. MoE 解决什么问题

阶段 03 的稠密 FFN（W4A8 + SwiGLU）每个 token 都要过**全部** FFN 参数。模型越大，FFN 越宽，每 token 的计算/带宽线性增长。MoE 换思路：**把一个大 FFN 拆成 E 个专家，每个 token 只激活 top-k 个**（k≪E）。

```
稠密 FFN：  每 token 过 [H, I] 全部参数            ← 激活 = 全部
MoE：       E 个专家各 [H, I]，router 选 top-k      ← 激活 = k/E
            out = Σ_{j∈topk} route_w[j] · Expert_j(x)  (+ shared expert)
```

- **总参数量大、激活参数少**：比如 E=128、k=8，总参数是稠密的 128 倍，但每 token 只算 8/128。模型容量上去，单 token 成本可控。
- **端侧权衡**：MoE 省计算，但**所有专家权重都要常驻内存**（不知道下个 token 路由到谁）。所以端侧 MoE 是「内存换计算」——权重尽量量化（W4）压体积，计算靠稀疏激活省。这正是本库提供 W4 专家 + slot bank  paging 的动机。
- **共享专家（shared expert）**：部分架构（DeepSeek/Ling）有一个**所有 token 都过**的共享专家，捕获公共知识，路由专家捕获差异化知识。共享专家系数恒为 1，每 token 贡献一次。

### 1.1 职责划分：router 在外部

本接口**只做专家计算与加权合并**，routing IDs 和系数由调用方算好传入（[MOE.md:4-6](rknpu2_matmul_open/docs/MOE.md#L4)）：

```
调用方：router（gate 投影 + softmax/top-k）→ expert_ids[rows,k] + route_weights[rows,k]
kernel：输入量化 → gather → gate/up GEMM → SwiGLU+量化 → down GEMM → 加权合并
调用方：残差连接、下一层
```

`expert_ids[rows,top_k]` 是路由到的专家编号，`route_weights[rows,top_k]` 是非负有限系数（**不做隐式 top-k 归一化**，调用方负责）。允许重复 ID（按 slot 顺序求和）；**零系数在 gather 前就省略该路由**（[moe_w8.cpp:593-595](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L593)）。

## 2. SwiGLU 专家数学

每个专家是一个 SwiGLU FFN，三个权重矩阵（[expert 描述符, moe_w8.h:47-54](rknpu2_matmul_open/include/rk_npu_moe_w8.h#L47)）：

| 权重 | 形状 | 量化 | 说明 |
|---|---|---|---|
| `gate_up` | `[H, 2*I]` | INT8，gate 列在前、up 列在后 | 一次 GEMM 同时出 gate 和 up |
| `down` | `[I, H]` | INT8 | 隐层投回 hidden |
| `gate_up_scales` | `[2*I]` | FP32 正有限 | 逐输出通道 scale |
| `down_scales` | `[H]` | FP32 正有限 | 逐输出通道 scale |

计算（H=hidden，I=intermediate）：

```
gate = x @ Wgateᵀ          up = x @ Wupᵀ        ← gate_up GEMM 一次出两半
hidden = SiLU(gate) * up = (gate / (1+exp(-gate))) * up   ← SwiGLU
out_expert = hidden @ Wdownᵀ                    ← down GEMM
out = Σ route_w[j] · out_expert_j  (+ 1.0 · shared)
```

gate/up 合并成 `[H,2*I]` 一次 GEMM，是阶段 03 融合 FFN 的同一技巧——少一次输入读取、少一个 kernel。SwiGLU 的 SiLU 用共享的 **degree-7 FP32 exp 多项式**（与稠密 W4A8 共用，[MOE.md:61-64](rknpu2_matmul_open/docs/MOE.md#L61)），AArch64 用分支自由饱和到 [-80,80]，gate<-80 映射到带符号零。

## 3. API 三对象与配置包络

与阶段 05/06 一致的「不可变权重 + 可复用 workspace + 阻塞 run」三件套：

- **`weights_create`**（[moe_w8.cpp:382 Weights](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L382)）：拷贝并打包 `routed_experts+shared_expert` 个专家描述符成 native INT8/INT4 B 布局。源数组创建后即可释放。权重**不依赖 batch 长度或 A 布局**。
- **`workspace_create`**（[moe_w8.cpp:505 Workspace](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L505)）：为至多 `max_rows` 个 token 分配 scratch + 寄存器模板。同一 workspace 可在 successive 调用接受**不同但几何匹配的不可变权重**（跨层复用）。
- **`run_f32` / `run_quantized`**（[moe_w8.h:161-168](rknpu2_matmul_open/include/rk_npu_moe_w8.h#L161)）：前者每行用 nearest-even 量化一次；后者接受紧凑 INT8 + 每行一个 FP32 scale，不改码/scale。都返回紧凑 FP32 `[rows,H]`。

**配置包络**（[valid, moe_w8.cpp:293-310](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L293)）：H=64..1536（32 倍数）、I=32..512（32 倍数）、1..128 路由专家、top-k≤8、0 或 1 个同宽共享专家、max_rows 1..256、NPU 核 1/2/3、CPU 线程 1..4。normal/native-A 用保守 M tile 128/84；小形状/少专家只用需要的核。

## 4. 路由调度：把稀疏变稠密（本阶段核心）

MoE 的工程难点：token 路由是**稀疏、不规则**的（每个专家收到的 token 数不定），但 NPU GEMM 要**稠密、规则**的批量。`Workspace::run` 的调度段（[moe_w8.cpp:591-627](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L591)）做四件事：

```
① 按专家分组：groups[e] = 路由到 e 的 (token, slot) 列表（零系数省略，shared 追加）
② 切 tile：每组按 tile（W4=64 / native=84 / normal=128）切成若干 Job
③ 按行数降序 stable_sort：大 Job 先放（贪心装箱，减少尾部碎片）
④ 贪心核平衡：每个 Job 放当前累计 cost 最小的核，cost += rows+32
```

```cpp
std::stable_sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b){ return a.rows > b.rows; });
for (auto& j : jobs) {
    j.core = min_element(cost, cost+cores) - cost;   // 放最闲的核
    if (!mixed_chain || j.w4) cost[j.core] += j.rows + 32;  // +32 是固定开销估计
}
```

`+32` 是每个 Job 的固定启动开销估计，避免把大量小 Job 堆到一个核。**共享专家在混合链里特殊处理**：它拥有所有 token，把整行 Job 记到 one core 会扭曲剩余路由专家的放置，所以共享专家的 N 列**切分到所有核**（见 §7），cost 不计入单核（[moe_w8.cpp:615-617](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L615)）。

每个 Job 配两个 GEMM：gate/up `[rows, 2I, H]` 和 down `[rows, H, I]`，输出 INT32、C 布局 native N4_M4（[moe_w8.cpp:618-622](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L618)）。

## 5. NPU gather：分散行 → 连续 GEMM 输入

分组后，一个 Job 的 token 行在原输入里是**分散**的（token 0,5,9,...）。GEMM 需要连续 A。本库用 **NPU DPU-RDMA 做 gather**（默认且唯一 dispatch，[MOE.md:5-6](rknpu2_matmul_open/docs/MOE.md#L5)）：把分散行 copy 成连续/native 布局的 GEMM 输入。

`I8Copy`（[regs.h:10](rknpu2_matmul_open/src/rk_npu_moe_regs.h#L10)）描述一次行拷贝：source 连续、destination 可 row-major 或 native K16/M16，通道数 32..**7680**（`I8_COPY_MAX_CHANNELS`，[regs.h:11](rknpu2_matmul_open/src/rk_npu_moe_regs.h#L11)）。`build_gather`（[moe_w8.cpp:149](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L149)）用**预制的 copy 寄存器模板**（`prepare_copies`），每次只 patch 7 个地址/通道字段，重写 PC 链边界——避免每调用重建 regcmd。

- normal-A：连续 token 行可合并成一次宽 copy（≤7680 通道），减少 task 数（[moe_w8.cpp:686-691](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L686)）。
- **gather 是独立一次 submit**，先于 GEMM 完成（[moe_w8.cpp:153-154 注释](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L153)），每核拥有不相交输出。
- W4 单 token 有专门的高/低 nibble 双 copy（[moe_w8.cpp:680-684](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L680)）。

这是阶段 02「PC 链 + 描述符 + 模板 patch」机制的实战：**热调用复用所有 device 分配和模板，只有 CPU 调度向量可能分配**（[MOE.md:50-51](rknpu2_matmul_open/docs/MOE.md#L50)）。

## 6. 一次调用的数据通路（时序图）

`Workspace::run`（[moe_w8.cpp:563](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L563)）七段，计时分别统计（[timings, moe_w8.h:56-62](rknpu2_matmul_open/include/rk_npu_moe_w8.h#L56)）：

```
 CPU/NPU                                    DDR / 输出
  │ ① input_us：FP32→INT8 nearest-even（每行 maxabs/127）；W4 再 split32 高低 nibble
  │ ② schedule_us：分组→切tile→降序排序→贪心核平衡
  │ ③ build_us：gather/gate/down/middle 寄存器模板 patch
  │ ④ gather_us：NPU DPU-RDMA 分散行→连续 A ──► gate_a
  │ ⑤ gate_us：gate/up GEMM（INT8→INT32）──► gate_c [rows,2I]
  │ ⑥ middle_cpu_us：CPU 融合 SwiGLU+量化 ──► down_a（INT8，直接写 Down 布局）
  │    （或 middle_npu_us：NPU LUT dequant/SiLU，见 §9）
  │ ⑦ down_us：down GEMM（INT8→INT32）──► down_c [rows,H]
  │ ⑧ combine_us：CPU 按 route_w 加权求和（+shared×1）──► output[rows,H] FP32
  ▼
```

注意 **middle 在 CPU**（默认）：gate GEMM 出 INT32 partial 后，CPU 做 dequant→SwiGLU→maxabs→量化→直接写 down 输入，**不落地 gate/up 分离数组、不做第二次 maxabs 扫描、不拷中间 A8**（[MOE.md:55-59](rknpu2_matmul_open/docs/MOE.md#L55)）。

## 7. CPU middle 融合 kernel

`swiglu_quantize_row`（[moe_cpu.cpp:38](rknpu2_matmul_open/src/rk_npu_moe_cpu.cpp#L38)）一次处理一行的全部 I 个通道，W8/W4/混合专家**共用同一 kernel**：

```cpp
for (n = 0; n < channels; n += 16) {
    gate = dot4(partial, n)        * input_scale * weight_scales[n];      // INT32→FP32 dequant
    up   = dot4(partial, channels+n)* input_scale * weight_scales[channels+n];
    vmax = max(vmax, swiglu_fp32::apply16(gate, up, hidden+n));           // 融合 SwiGLU + maxabs
}
scale = maxabs ? maxabs/127 : 1;                                          // 全零行 scale=1
for (n ...) { q = quant16(hidden+n, 1/scale); 直接写 Down 输入布局; }      // nearest-even
```

- **`dot4`**（[moe_cpu.cpp:10](rknpu2_matmul_open/src/rk_npu_moe_cpu.cpp#L10)）：从 native INT32 partial 取 4 通道，W4 还要加 correction 并跨 wave 累加 K partial。
- **三种输出布局**（[MiddleLayout, moe_cpu.h:28](rknpu2_matmul_open/src/rk_npu_moe_cpu.h#L28)）：`I8Normal`（row-major）、`I8Native`（K16/M16）、`I4Native`（高低 nibble，`pack_nibbles`）。量化后**直接写进 down GEMM 要的布局**，省一次重排。
- **W4 correction**：INT4 权重打包时记录每列 `Σ 8*weight`（[moe_w8.cpp:365](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L365)），middle 里 `integer_at = i4_value + correction` 一次补回（[moe_cpu.h:13](rknpu2_matmul_open/src/rk_npu_moe_cpu.h#L13)）。多 wave 是 W4 gate/up 的 K≤512 partial 累加。

### 7.1 nearest-even：MoE 与稠密 W4A8 的关键差异

MoE 的输入量化和隐层量化都用 **nearest-even（银行家舍入）**，而稠密 W4A8 用 ties-away（[moe_cpu.cpp:23 注释](rknpu2_matmul_open/src/rk_npu_moe_cpu.cpp#L23)）：

```cpp
// fraction==0.5 时舍入到偶数 code
if (fraction > .5f || (fraction == .5f && (code & 1))) ++code;
```

AArch64 用 `vcvtnq_s32_f32`（n=nearest-even）而非 `vcvtq`（ties-away）。**这个差异是有意的**：MoE 多专家加权求和会累积舍入误差，nearest-even 统计上无偏，更适合多路合并。笔记阶段 03 讲的稠密 W4A8 是 ties-away，两者不能混用 scale 规则。

## 8. W8 / W4 / 混合模式与 slot bank

`Mode` 三种（[moe_w8.cpp:368](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L368)）：

| 模式 | 路由专家 | 共享专家 | 入口 |
|---|---|---|---|
| `W8` | INT8 | INT8 | `rk_npu_moe_w8_*` |
| `RoutedW4SharedW8` | INT4 | INT8 | `rk_npu_moe_w4_*` |
| `W4` | INT4 | INT4 | `rk_npu_moe_quant_*` |

- **W4 几何**：H/I 须 64 倍数，H≤8128（后续 INT8 执行的安全 INT4 task 宽度，[moe_w8.h:83-87](rknpu2_matmul_open/include/rk_npu_moe_w8.h#L83)）。路由 gate/up 用 **certified K≤512 partial**（`gate_tile=min(H,512)`，多 wave 累加），共享 W8 保留 full K。
- **混合联合链**（`mixed_chain`）：W4 路由 + W8 共享**同一次命令链调度**。共享专家拥有所有 token，把它的 **N 列切到所有核**（[moe_w8.cpp:656-676](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L656)），每 N slice ≥64 列（native INT8 输出 view 至少 256 字节）；路由专家保留各自 K partial。`build_i4` 把 INT4 body 和 INT8 body 拼进同一链（[moe_w8.cpp:90-118](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L90)）。
- **16 MiB bank 限制**：W4 权重按 `bank_experts = 16MiB/(H*N)` 分 bank 分配，**约束单个 IOVA 分配大小但保持每专家常驻**（[moe_w8.cpp:404-413](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L404)）；驱动≥908 加 `RK_NPU_MEM_IOMMU_LIMIT_IOVA_ALIGNMENT`（阶段 02 的 IOVA 对齐 quirk）。

### 8.1 可变 slot bank：端侧专家 paging

专家太多放不进内存时，用**物理 slot bank**（[moe_w8.h:111-138](rknpu2_matmul_open/include/rk_npu_moe_w8.h#L111)）：

- `quant_slots_create`（路由 W4，shared=0）/ `w4_slots_create`（路由 W4 + 一个不可变共享 W8）创建**可变路由 slot**。
- `import_expert` / `export_expert`：slot 的 packed record 是**本 kernel recipe 的 native cache 数据，不是 checkpoint 张量**；保留整数码、FP32 scale、INT4 correction，blob version 2，与全 W4 bank 字节兼容（现有 store 无需重打包）。
- **只有路由 slot 可 import/export**；共享 W8 不可被导出或覆盖成路由 slot。每个被选 slot 必须先初始化；import 只能在两次阻塞 run 之间。
- `swap_slots`（[moe_w8.cpp:935](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L935)）：**交换两个 bank 的 slot 存储与元数据，不拷权重、不 sync**——staging bank 预取下一批专家，与 active bank 原子交换，实现低延迟 paging。存储所有权随 slot 走。
- 调用方拥有「逻辑专家→物理 slot」映射与 slot 生命周期。

**共享专家陷阱**（[MOE.md:130-134](rknpu2_matmul_open/docs/MOE.md#L130)）：共享专家每输入行贡献一次（系数 1）。若调用方把一个 token 展开成多个路由 assignment 分别调用，**不要每次都挂共享权重**——那会重复计算和贡献。paged runtime 可把 once-per-token 共享 FFN 单独保留，直到能合并提交该行的所有路由 assignment。

## 9. 可选 NPU LUT middle

`config.middle=RK_NPU_MOE_MIDDLE_NPU_LUT`（[moe_w8.h:19-25](rknpu2_matmul_open/include/rk_npu_moe_w8.h#L19)）显式启用 **I=512** 的近似 NPU dequant/SiLU 路径：FP16 系数、FP32 主张量、[-8,8] 上的 SiLU 表、4096 输出 carrier。MUL/requant 和最终加权合并仍在 CPU。

- 不支持的 half 系数**直接失败**，不静默退 CPU（[moe_w8.cpp:574](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L574)）。
- **LUT refresh 紧接 DPU 消费者之前**；调用方必须在此阻塞调用期间**序列化竞争的 NPU 用户**（SDK/其他算子可能改硬件 LUT）。
- 计时报告**含 LUT refresh 的完整调用时间**，`lut_load_us` 单独可用；要复现「LUT 已就绪」的实验延迟需减去该字段（[MOE.md:77-79](rknpu2_matmul_open/docs/MOE.md#L77)）。
- 改变数值结果，需模型质量验证。这与阶段 04 stable softmax 的 NPU LUT exp 是同一类「硬件 LUT 近似 + 调用方序列化」工程模式。

## 10. 数值边界与限制

- 输入量化 nearest-even、maxabs/127（全零行 scale=1）；隐层同规则。**内部激活必须有限、行 scale 及倒数可 FP32 表示**——middle 热 kernel 不扫描/校验中间值，公开输入校验只在 API 边界（[moe_cpu.h:39-42](rknpu2_matmul_open/src/rk_npu_moe_cpu.h#L39)）。
- 拒绝：非法路由/scale、输入 NaN、input/output 重叠、形状/domain 不匹配（[moe_run, moe_w8.cpp:812-820](rknpu2_matmul_open/src/rk_npu_moe_w8.cpp#L812)）。
- **不 reset、不 retry 失败的 NPU submit**；workspace 非重入（BUSY）；不可变兼容权重可每 run 重绑，但须同 ctx/domain。
- 最终求和按 **route slot 顺序，再共享专家**；无隐式归一化。
- 未实现：group-wise W4、不同共享专家宽度、router kernel、CPU/NPU 请求重叠。

## 11. 动手：WSL2 CPU-only 契约

`test_moe_cpu`（[test_moe_cpu.cpp:89](rknpu2_matmul_open/tests/test_moe_cpu.cpp#L89)）纯 CPU 校验 middle kernel，不开设备。本环境已验证通过：

```bash
cmake --build build-host --target test_moe_cpu -j16
./build-host/test_moe_cpu   # PASS MoE middle: W8/W4 multiwave, exact scales/codes, three layouts, zero, row guards
ctest --test-dir build-host -R moe_cpu --output-on-failure   # moe_cpu Passed
```

它遍历 rows{1,5,33}×channels{32,64,512}×三种布局×{零行,非零}×W4 waves{1,2,4}，逐条印证：

- **精确 row scale**：`swiglu_quantize_row` 返回的 scale 与独立 FP32 参考 `maxabs/127` **逐位相同**（`memcmp`）。
- **精确 code**：每个量化码与 `lrint(clamp(hidden/scale))` 一致（nearest-even）。
- **三种布局**寻址正确；**W4 多 wave** partial 累加 + correction 正确。
- **零行** scale=1；**row guard**：输出 buffer 前后 32 字节哨兵 `0x5a` 不被踩（验证不越界写）。

`test_moe_w8` / `test_moe_quant` 才需真机：独立整数/浮点 oracle、A/B/A 权重重绑、batch 切换、重复 ID、零输入、domain 不匹配、混合 slot bank 旋转、H8128 边界、少于请求核数的 Job 等。

## 12. 本阶段要点

1. **MoE = 稀疏激活 FFN**：E 专家选 top-k，总参数大、激活少；端侧是「内存换计算」，权重尽量 W4 压体积 + slot paging。
2. **难点在调度不在 GEMM**：按专家分组→切 tile→行数降序→贪心核平衡（cost+=rows+32），把稀疏不规则路由变成稠密规则批量 GEMM。
3. **NPU gather 是唯一 dispatch**：DPU-RDMA 把分散 token 行 copy 成连续 A，预制模板只 patch 地址字段，独立 submit 先于 GEMM。
4. **CPU middle 融合**：INT32 partial→FP32 dequant→SwiGLU→maxabs→nearest-even 量化→直接写 Down 布局，省分离数组/二次扫描/中间拷贝；W8/W4/混合共用。
5. **nearest-even 是 MoE 的有意选择**：多专家加权求和累积舍入误差，银行家舍入统计无偏（区别于稠密 W4A8 的 ties-away）。
6. **W4/混合/slot bank**：路由 W4 K≤512 partial + 共享 W8 full K 联合链、共享 N 列切全核、16 MiB bank 约束 IOVA、import/export/swap 实现专家 paging（swap 不拷不 sync）。
7. **工程模式延续**：不可变权重 + 可复用 workspace、模板 patch 复用 PC 链、BUSY 非重入、不 reset/retry、NPU LUT 近似 + 调用方序列化、共享专家每 token 一次。

**与前面阶段的联系**：阶段 03 的 W4A8/W4A4 量化 GEMM 是 MoE 专家的**算力底座**（gate/up/down 都是量化 GEMM）；阶段 05 MLA「kernel 只做中间一段、router/投影归调用方」的职责哲学在这里延续（router 外部）；阶段 06 GDN 的「CPU/NPU 分工 + 模板化寄存器链」在这里同样适用（CPU middle + NPU gather/GEMM）。MoE 把量化 GEMM 从「单个稠密 FFN」扩展到「稀疏路由的专家集合」，核心新增是**调度 + gather + 加权合并**这一层。

**下一步可选**：融合 FFN（W4A8 + SwiGLU 稠密路径，MoE 专家的单专家原型）、真机 RK3588 bring-up 与端到端 profiling（把 attention/MLA/GDN/MoE 串成完整 decoder 层）。