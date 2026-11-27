# 变更记录

本笔记的所有重要变更都记录在此文件中。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号采用 [语义化版本](https://semver.org/lang/zh-CN/)。

## [未发布]

### 新增
- **源码版本对齐说明**：README 标注笔记基于 `rknpu2_matmul_open` commit `3be24de`，克隆配套项目后可 `git checkout` 到该 commit 以对齐笔记中的行号引用。
- **贡献指南**：新增 [CONTRIBUTING.md](./CONTRIBUTING.md)，说明如何提交 Issue / PR、提交规范与内容原则。

## [1.0.0] - 2026-11-27

### 新增
- **序言**：`序言-为什么NPU比CPU更快.md`，从执行模型、计算单元、并行度、数据通路、精度支持五个层面对比通用 CPU 与领域专用 NPU，阐明算子级加速的本质与端侧分工。
- **12 个阶段章节**：
  - 阶段 01：WSL2 CPU-only 测试（环境搭建 + 可移植性地图）
  - 阶段 02：核心数据通路（驱动层、寄存器命令流、PC 链、多核提交）
  - 阶段 03-1：量化算子 W8A8（量化数学、NEON 打包、split-K）
  - 阶段 03-2：量化算子 自动调优（候选空间、锚点验证、cache）
  - 阶段 03-3：量化算子 W4A8/W4A4（INT4 分解、NEON 归约、认证边界）
  - 阶段 04：注意力与 KV Cache
  - 阶段 05：MLA 潜注意力
  - 阶段 06：GDN/KDA 门控线性注意力
  - 阶段 07：MoE 混合专家
  - 阶段 08：融合 FFN（W4A8 + SwiGLU 稠密路径）
  - 阶段 09：量化数学专题（旋转量化、per-group scale、MSD 误差界）
  - 阶段 10：DCOMP 压缩编解码与融合算子
- **README**：项目说明、章节目录、源码引用说明、致谢（感谢 `rknpu2_matmul_open` 作者 @happyme531）。
- **LICENSE**：MIT License，署名 zaidao2023。
- **.gitignore**：排除 PDF、`__pycache__` 等非文档产物。

[未发布]: https://github.com/zaidao2023/rknpu2_notes_open
[1.0.0]: https://github.com/zaidao2023/rknpu2_notes_open/releases/tag/v1.0.0
