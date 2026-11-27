# RKNPU2 端侧部署学习笔记

> 作者：**zaidao2023**
> 配套开源项目：[rknpu2_matmul_open](https://github.com/happyme531/rknpu2_matmul_open) —— RK3588 RKNPU2 上直接编程 NPU 寄存器的 LLM 矩阵乘法库（绕过 RKNN 编译器与运行时，直连 Linux `rknpu` DRM 驱动）。

本仓库是 **rknpu2_matmul_open 的学习笔记**，以「一章一个 Markdown」组织，按从环境搭建到算子精读、再到量化数学的路径，逐章拆解端侧大模型部署的核心技术。**仅包含 Markdown 文档**，不含 PDF 与构建脚本。

## 内容概览

笔记围绕"直接寄存器编程"这一核心，覆盖端侧部署的完整技术栈：

| 阶段 | 主题 | 文件 |
| --- | --- | --- |
| 序言 | 为什么 NPU 比 CPU 更快处理算子 | `序言-为什么NPU比CPU更快.md` |
| 01 | WSL2 CPU-only 测试（环境搭建 + 可移植性地图） | `阶段01-WSL2-CPU-only测试.md` |
| 02 | 核心数据通路（驱动层、寄存器命令流、PC 链、多核提交） | `阶段02-核心数据通路.md` |
| 03-1 | 量化算子 W8A8（量化数学、NEON 打包、split-K） | `阶段03-量化算子-W8A8.md` |
| 03-2 | 量化算子 自动调优（候选空间、锚点验证、cache） | `阶段03-量化算子-自动调优.md` |
| 03-3 | 量化算子 W4A8/W4A4（INT4 分解、NEON 归约、认证边界） | `阶段03-量化算子-W4A8-W4A4.md` |
| 04 | 注意力与 KV Cache | `阶段04-注意力与KV-Cache.md` |
| 05 | MLA 潜注意力 | `阶段05-MLA潜注意力.md` |
| 06 | GDN/KDA 门控线性注意力 | `阶段06-GDN-KDA门控线性注意力.md` |
| 07 | MoE 混合专家 | `阶段07-MoE混合专家.md` |
| 08 | 融合 FFN（W4A8 + SwiGLU 稠密路径） | `阶段08-融合FFN-W4A8-SwiGLU.md` |
| 09 | 量化数学专题（旋转量化、per-group scale、MSD 误差界） | `阶段09-量化数学专题.md` |
| 10 | DCOMP 压缩编解码与融合算子 | `阶段10-DCOMP与融合算子.md` |

## 阅读方式

- **按顺序读**：从序言到阶段 10，逐层深入。序言讲清 NPU 的算子级优势，阶段 01/02 是地基（环境 + 驱动层），阶段 03 是量化核心，04~08 是各类注意力/FFN 算子，09/10 是数学与工程的收束。
- **按需查阅**：每章自包含，章节间用相对路径互相引用。

## 关于源码引用

笔记中大量引用了 `rknpu2_matmul_open` 项目的源码，链接形式为 `rknpu2_matmul_open/src/...` 或 `rknpu2_matmul_open/include/...`，并标注行号（如 `rknpu2_matmul_open/src/rk_npu_core.cpp:409`）。

**版本对齐**：本笔记基于 `rknpu2_matmul_open` 的 commit **`3be24de`**（`3be24de319b140f95d94634f00c0d6f8df5e96b3`，提交信息 `perf(attention): batch M128 LUT work in 2D tiles`）。笔记中的行号均对应该版本；源码演进后行号可能偏移，请以该 commit 为准。

**这些链接指向开源源码项目，不在本仓库内。** 阅读时如需跳转源码，请先克隆配套项目并切到对应 commit：

```bash
git clone https://github.com/happyme531/rknpu2_matmul_open.git
cd rknpu2_matmul_open
git checkout 3be24de319b140f95d94634f00c0d6f8df5e96b3
```

克隆后，笔记中的相对路径即可在本地解析。若未克隆，链接作为"源码位置参考"仍有阅读价值。

## 环境与构建

笔记中涉及的 WSL2 构建、CPU-only 测试等操作，均以脚本化命令呈现（见阶段 01）。本仓库不包含这些脚本与 PDF 产物，仅保留讲解文档。

## 致谢

本笔记能够成型，完全依托于开源项目 **[rknpu2_matmul_open](https://github.com/happyme531/rknpu2_matmul_open)**——一个面向 RK3588 RKNPU2、直接编程 NPU 寄存器的高性能 LLM 矩阵乘法库。它绕过了 RKNN 编译器与运行时，以最底层的方式展示了端侧 NPU 算子级加速的完整实现，是本笔记精读与推导的全部素材来源。

在此**向该项目的作者 [@happyme531](https://github.com/happyme531) 致以诚挚的感谢**：感谢其将这一深入到寄存器与驱动层的端侧部署实现完整开源，提供了如此高质量的学习样本。本笔记的所有源码引用、行号对照与机制讲解，均基于该项目的代码，特此说明并致谢。

## 许可

本笔记文档采用 [MIT License](./LICENSE)，作者署名 **zaidao2023**。配套源码项目的许可以其自身仓库为准。

## 说明

- 笔记为个人学习过程中的精读与推导整理，力求与源码实现逐行对应，但不保证与项目后续版本完全一致。
- 欢迎指出与源码不符之处，可提交 Issue 或 PR 修正——参与方式见 [贡献指南](./CONTRIBUTING.md)。
