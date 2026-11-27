# 阶段 01 · WSL2 CPU-only 测试

> 学习项目：[rknpu2_matmul_open](rknpu2_matmul_open)——RK3588 RKNPU2 的开源 LLM 矩阵乘法库。
> 本阶段目标：**不依赖 NPU 硬件**，在 WSL2 宿主上构建并跑通全部 CPU-only 测试，建立对"CPU 侧职责"的第一手认识。这一章既是环境搭建记录，也是整个项目的**可移植性地图**：哪些代码离开 NPU 也能跑、怎么跑、怎么扩展。

## 1. 为什么从 CPU-only 测试开始

项目把 **CPU-only 路径作为一等公民**：`CMakeLists.txt` 有一个专门的聚合目标 [rknpu2_matmul_open_cpu_tests](rknpu2_matmul_open/CMakeLists.txt#L432)，一次性依赖 35 个编译单元（各算子 CPU 参考、公开头 C 编译、设备 mock 等）。所有需要 NPU 硬件的执行路径被排除，但**packing（数据重排）、量化/反量化、split-K 归约、布局 oracle、自动调优逻辑、设备发现错误处理**全部保留。这是在没有 RK3588 板子时理解"端侧部署中 CPU 做什么"的最佳入口，也是后续所有阶段的基础。

CPU-only 能覆盖的，本质是**数据变换与数值逻辑**；不能覆盖的是**硬件执行与提交时序**。分清这条边界，后面读每个算子时就知道哪部分能脱机验证、哪部分必须真机。

## 2. 环境搭建（WSL2 Ubuntu-20.04，无 sudo）

### 2.1 已有条件

- WSL2 Ubuntu-20.04（已迁移到 D 盘）
- gcc/g++ 9.4、make、16 核
- 用户态 cmake 4.3.1：`~/tools/cmake-4.3.1-linux-x86_64/`

### 2.2 问题：GCC 9.4 太旧

首次构建失败：源码使用 `_Float16` 类型（如 [rk_npu_moe_regs.h:72](rknpu2_matmul_open/src/rk_npu_moe_regs.h#L72)、[rk_npu_quant_matmul.cpp:1226](rknpu2_matmul_open/src/rk_npu_quant_matmul.cpp#L1226)），该特性 **GCC 12+** 才支持；无 sudo、focal 源里也没有 gcc-12。

### 2.3 解决方案：用户态 conda-forge GCC

1. 从清华 TUNA 镜像下载 Miniforge3 安装到 `~/miniforge3`（GitHub 直连极慢）；
2. 配置 TUNA conda 镜像，创建编译器环境：

```bash
~/miniforge3/bin/conda create -y -n cxx -c conda-forge gcc_linux-64 gxx_linux-64
```

得到 **conda-forge GCC 16.2.0**，完全用户态、无需 sudo。工具链就位后用 `export PATH="$HOME/miniforge3/envs/cxx/bin:$PATH"` 切换。

### 2.4 wsl.exe 调用坑（重要经验）

通过 `wsl.exe -d Ubuntu-20.04 -- bash -lc '...'` 传内联命令时踩了三个坑：

1. **Git Bash 的 MSYS2 路径转换**：未加防护的 `/mnt/h/...` 会被改写成 `C:/Program Files/Git/mnt/h/...`。解决：命令前加 `MSYS_NO_PATHCONV=1`。
2. **变量赋值丢失**：内联命令里 `CM=~/tools/...`、`CC=$HOME/...` 展开为空。
3. **可靠模式：脚本文件**。把命令写进脚本放共享目录，在 WSL 内执行：

```bash
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-20.04 -- bash /mnt/h/work/deploy_model/<script>.sh
```

本项目沉淀的辅助脚本：build_and_test_wsl.sh（从头配置+构建 CPU 测试目标）、build_host_wsl.sh（仅配置）、以及后续各阶段的 `build_*_wsl.sh` / `*_wsl.sh`。

## 3. 构建

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_C_COMPILER=$HOME/miniforge3/envs/cxx/bin/x86_64-conda-linux-gnu-gcc \
  -DCMAKE_CXX_COMPILER=$HOME/miniforge3/envs/cxx/bin/x8664-conda-linux-gnu-g++
cmake --build build-host --target rknpu2_matmul_open_cpu_tests -j16
```

配置检测：GNU 9.4 探测 → 改用 conda GCC 16.2.0 → OpenMP 4.5 找到 → 聚合目标 100% 构建成功。`rknpu2_matmul_open_cpu_tests` 这个聚合目标本身就是"CPU-only 是一等公民"的证据：它把各算子的 CPU 参考实现、公开头的纯 C 编译、设备 mock 统一收拢，一次构建即可。

## 4. 测试清单：26 项分别验证什么

```bash
OMP_NUM_THREADS=4 ctest --test-dir build-host --output-on-failure -j4
```

**当前实测：26/26 全部通过，总耗时 1.90 秒**（16 核 -j4）。下表按功能域列出每一项的验证内容（名称为 ctest 注册名，均可从 [CMakeLists.txt](rknpu2_matmul_open/CMakeLists.txt) 的 `add_test` 追溯到源码）：

| # | 测试 | 目标/入口 | 验证内容 |
|---|---|---|---|
| 1 | `device` | test_device | **mock DRM 设备**：open 失败清理、fd 泄漏、驱动版本查询失败路径，无需真机 |
| 2 | `attention_command_memory_cpu` | test_attention_command_memory | 注意力命令内存布局（条件目标） |
| 3–4 | `gdn_cpu` / `gdn_static_cpu` | test_gdn | GDN/KDA 门控线性注意力的元数据与静态规划契约 |
| 5–7 | `attention_f16_cpu` / `_pipeline` / `_causal` | test_attention_f16* | FP16 注意力及其流水线/因果掩码变体的 CPU 参考 |
| 8 | `mla_f16_cpu` | test_mla_f16 | MLA 潜注意力 CPU 参考 |
| 9–10 | `mm_cpu` / `mm_tf32_cpu` | test_mm / test_mm_tf32 | FP16 matmul 与 TF32 补偿的 CPU 内核（`--cpu`） |
| 11 | `cpu_kernels` | test_cpu_kernels | **pack/unpack/累加/反量化核**：正确性逐位校验 + 吞吐基准 |
| 12 | `moe_cpu` | test_moe_cpu | MoE CPU 中间层融合（SwiGLU+量化写 Down 布局） |
| 13 | `i4_cpu` | test_i4_cpu | I4 打包与 native/normal 布局 |
| 14 | `w4a4_linear_cpu` | test_w4a4_linear_cpu | FlatQuant/W4A4：LAC scale 公式、nearest-even INT4 打包 |
| 15 | `w4a8_cpu` | test_w4a8_cpu | W4A8 内核 |
| 16 | `w4a8_reduction` | test_w4a8_reduction | W4A8 归约（CPU/NPU 后端契约） |
| 17 | `w4a8_swiglu_cpu` | test_w4a8_swiglu --cpu | 融合 SwiGLU 归约：全几何 bitwise |
| 18 | `w4a8_ffn_cpu` | test_w4a8_ffn --cpu | 融合 FFN 的行 scale 边界（零/subnormal/FLT_MIN/非有限） |
| 19 | `i4_bounds` | test_i4_bounds | INT4 数值边界检查 |
| 20 | `autotune_cpu` | test_autotune_cpu | 自动调优策略逻辑 |
| 21 | `mm_gelu_cpu` | test_mm_gelu --cpu | GELU 参数契约（数值需真机） |
| 22 | `mm_tune_cpu` | test_mm_tune --cpu | matmul 调优（`--cpu`） |
| 23 | `panel_layout` | test_panel_layout | panel8 输入布局 |
| 24 | `dcomp_codec` | test_dcomp_codec | DCOMP 编解码 roundtrip + 畸形流拒绝 + RTN 验证 |
| 25 | `w4a8_low_cpu_host` | test_w4a8_low_cpu --host | 低 CPU 占用 host 路径 |
| 26 | `w4a8_tune_layout_cpu` | test_w4a8_tune_layout_cpu | 调优布局 |

几个观察：
- **"逐位/全几何"型**（11、17、24）是最强证据——它们直接比对参考实现的每一个字节；
- **"契约"型**（1、18、21）只验证边界与错误码，数值本身留给真机；
- **带 `--cpu`/`--host` 开关**的入口（9、16、17、18、21、22、25）是同一测试程序里用 flag 切出的脱机分支。

## 5. CPU-only 覆盖了哪些代码路径

把 26 项背后的源码归一下类，就能看清"脱机能验证什么"：

| 类别 | 主要源码 | 是否需设备 |
|---|---|---|
| 数据重排内核（pack/unpack/累加/去量化） | [rk_npu_cpu_kernels.cpp](rknpu2_matmul_open/src/rk_npu_cpu_kernels.cpp) / [.h](rknpu2_matmul_open/src/rk_npu_cpu_kernels.h) | 否 |
| 量化/反量化与布局 | rk_npu_quant_matmul.cpp、rk_npu_w4a8_quant.cpp、rk_npu_w4a4_linear_cpu.cpp | 否 |
| 归约/split-K 求和 | rk_npu_w4a8_output.cpp、rk_npu_float_reduce.* | 否 |
| 注意力/MLA/GDN/MoE 的 CPU 参考 | rk_npu_attention_f16_cpu、rk_npu_mla_f16、rk_npu_gdn_cpu.h、rk_npu_moe_cpu.cpp | 否 |
| 自动调优决策 | rk_npu_w4a8_tune*.cpp、rk_npu_autotune_*.cpp | 否 |
| DCOMP 编解码 | [rk_npu_dcomp.cpp](rknpu2_matmul_open/src/rk_npu_dcomp.cpp) | 否 |
| 设备发现 / 句柄生命周期 | rk_npu_core.cpp + 测试内的 mock | 否（mock） |
| NPU 提交 / IOCTL / PC chain 执行 | rk_npu_core.cpp 的 submit 路径 | **是** |

结论：**凡是"给定输入产生确定输出"的数据变换，都能脱机验证；凡涉及"把命令交给硬件异步执行"的部分，必须真机。** 前一类占了端侧工作量的大头（量化、重排、归约、反量化），这正是 CPU-only 测试的价值所在。

以 `cpu_kernels` 为例，它把每条内核都和一个朴素参考实现逐元素比对，并报告 `i8_fused_c_f32_err max_abs=0 max_rel=0`（融合去量化与参考**完全一致**）——这类断言是后续所有精度优化的地基。

## 6. 微基准：test_cpu_kernels 的性能套件

`test_cpu_kernels` 除了正确性还能测吞吐（逻辑带宽 GB/s），直观印证"NPU 算矩阵、CPU 做数据搬运和量化"的分工。跑法：

```bash
./build-host/test_cpu_kernels            # 正确性
./build-host/test_cpu_kernels --suite    # 吞吐套件（多组形状）
```

一组样例数据（`M=128 K=6144 N=2048`、`loops=50 repeats=3`、`OMP_NUM_THREADS=16`）：

| 核函数 | 耗时 | 吞吐 | 说明 |
| --- | --- | --- | --- |
| i8_pack_a_native | 64.26 us | 12.24 GB/s | INT8 A 原生打包 |
| i8_unpack_c_native | 12419.19 us | 0.08 GB/s | INT32 C 原生解包（cold/大缓冲） |
| i8_fused_a_f16_dyn | 16089.95 us | 0.10 GB/s | FP16 动态逐 token 量化+原生打包 |
| i8_accum_c_i32 | 3021.31 us | 1.04 GB/s | INT32 累加（warm-cache） |
| f16_pack_a | 55.01 us | 28.59 GB/s | FP16 A 打包 |
| f16_unpack_d | 11.04 us | 47.49 GB/s | FP16 D 解包 |

> 注：`--suite` 会用默认 16 线程；数字随形状/线程/缓存状态变化，**相对量级**比绝对值更有意义——打包类（GB/s 高）远快于跨大缓冲的解包/融合（受内存带宽限制）。这些数字是后续判断"NPU 执行与 CPU 搬运能否重叠隐藏"的基准线。另可关注 `i8_fused_c_f32_err max_abs=0 max_rel=0`：融合去量化**逐位精确**。

## 7. 如何给一个新算子加 CPU-only 测试（方法论）

从这 26 项里能归纳出一套固定套路：

1. **写独立参考实现**：用朴素 C/C++（必要处 NEON）实现该算子的数学定义；
2. **脱机分支**：测试程序用 `--cpu`/`--host` flag 切换，脱机分支只调 CPU 参考与被测内核；设备分支 `rk_npu_open` 后才跑；
3. **逐位或误差界断言**：位精确的（pack/reduce/dequant）用 `memcmp`/`==`；近似的（量化/激活）用 `max_abs`/`max_rel` 容差；
4. **边界用例**：全零、subnormal、非有限输入、非法参数、guard 带不被覆写；
5. **登记**：`add_executable` + `if(BUILD_TESTING) add_test(...)`；纯参考类加入 `rknpu2_matmul_open_cpu_tests` 聚合目标；
6. **可选 mock**：像 `test_device` 那样在链接期替换设备接口，验证 open/查询的失败清理路径。

这套流程保证了项目在**没有板子的开发机上也能持续回归**——你后面每读一个算子，几乎都能在 `tests/` 找到它的 CPU-only 对应物。

## 8. 本阶段要点

1. **CPU-only 是无硬件学习端侧部署的入口**：packing、量化、归约、布局、调优逻辑全部可在宿主机验证；
2. **边界清晰**：数据变换类可脱机（占端侧工作量大头），硬件提交/时序类必须真机；
3. **工具链坑即知识**：`_Float16` 要求 GCC 12+、wsl.exe 的路径转换与变量丢失——环境知识比代码更常复用；
4. **测试即文档**：26 项覆盖从 pack 核到 GDN/MLA/DCOMP，逐位型（cpu_kernels/swiglu/dcomp）与契约型（device/ffn_scale/gelu）互补；
5. **微基准是优化标尺**：CPU 侧各核吞吐决定"overlap 能藏多少延迟"，fusion dequant 逐位精确是精度地基；
6. **可复制的方法论**：参考实现 + `--cpu` 分支 + 断言 + 边界 + 聚合目标，是给新算子加脱机测试的标准动作。

> 下一阶段：阶段 02 · 核心数据通路——精读设备层与内存模型，画出一次 GEMM 的完整时序图。