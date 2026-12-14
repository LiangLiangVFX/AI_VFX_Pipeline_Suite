<div align="center">

# 🎬 AI_VFX_Pipeline_Suite

**面向 Nuke 与 Unreal Engine 影视合成管线的多引擎 AI 发丝级视频抠像 & 测距算力套件**  
*Standalone Multi-Engine GPU AI Video Matting & Depth Backend Suite for Nuke / UE5 Pipelines*

[![Release](https://img.shields.io/badge/Release-v2.0.0-blue.svg)](https://github.com/LiangLiangVFX/AI_VFX_Pipeline_Suite/releases)
[![CorridorKey](https://img.shields.io/badge/CorridorKey%202.0-Linear%20Unmix-00c896.svg)](https://github.com/nikopueringer/CorridorKey)
[![MatAnyone 2](https://img.shields.io/badge/CVPR%202026-MatAnyone%202-success.svg)](https://github.com/pq-yang/MatAnyone2)
[![SAM2Matting](https://img.shields.io/badge/ECCV%202026-SAM2Matting-9b59b6.svg)](https://github.com/FudanCVL/SAM2Matting)
[![BiRefNet](https://img.shields.io/badge/2K%20Matting-BiRefNet--Dynamic%2FHR-ff6b6b.svg)](https://github.com/ZhengPeng7/BiRefNet)
[![DepthPro](https://img.shields.io/badge/UE5%20Depth-Depth%20Pro-38bdf8.svg)](https://github.com/apple/ml-depth-pro)
[![DCC](https://img.shields.io/badge/DCC-Foundry%20Nuke-f5a623.svg)](https://github.com/LiangLiangVFX/VFX_Pipeline_CamSync)

</div>

---

## 📖 项目概述 (Overview)

**`AI_VFX_Pipeline_Suite`** 是一套专为影视后期合成（Foundry Nuke）与虚幻引擎（Unreal Engine 5）制片管线打造的**纯后台、免网页端（ComfyUI-Free）、便携式多引擎 AI 视频抠像与单目测距算力基座**。

本项目采用工业界标准的 **“前端 DCC 插件仓 + 后端独立算力仓”解耦架构**：
* **前端交互层**：由配套仓库 **[VFX_Pipeline_CamSync](https://github.com/LiangLiangVFX/VFX_Pipeline_CamSync)**（`NukeWorkflowTool` / `CamWorkflowTools`）提供 Nuke 工具栏、交互面板与四模块横向正交节点网自动构建，以及 UE5 镜头对齐 AI 测距守护进程。
* **后端算力层（本仓库）**：封装独立的 `python_embeded`（Python 3.12 + PyTorch CUDA + OpenImageIO + PyAV + utils3d）物理隔离沙盒，集成 **BiRefNet-dynamic / HR-Matting**、**MatAnyone 2 (CVPR 2026)**、**SAM2Matting (ECCV 2026)**、**CorridorKey 2.0 绿/蓝幕神经解混** 与 **Depth Pro (UE5 AI 测距)**（并以 **RVM** 作为底层静默容错保底）。

---

## 🧠 五大 AI 引擎矩阵与协同分工 (Multi-Engine Matrix)

| 引擎名称 | 算法来源 | 核心定位与优势场景 | 引导机制 | 输出目录 / 用途 |
| :--- | :---: | :--- | :--- | :--- |
| **1. BiRefNet-dynamic / HR** | SOTA 2K Matting | **全自动高清万物抠像 & 首帧引导王牌**<br>默认优先 `BiRefNet_dynamic-matting` 保持宽屏原长宽比不压扁，缺失时自动回退 `BiRefNet_HR-matting` | 全自动无须引导 | `workarea/roto/birefnet` |
| **2. MatAnyone 2** | **CVPR 2026** | **影视级主角人像发丝天花板**<br>支持自定义人物入画锚点帧、双向全片传播、片头无人自动救场与首帧 2 秒预览 | BiRefNet 首帧/指定帧引导 + 多关键帧 Roto | `workarea/roto/matanyone2` |
| **3. SAM2Matting** | **ECCV 2026** | **万物防跟丢视频抠像之王 (`Base+` / `Tiny`)**<br>融合 SAM 2.1 记忆库与精确外接 Mask，专治剧烈打斗、遮挡、动物毛发与道具武器 | 原生 `Box+Point` + 多关键帧双向传播 | `workarea/roto/sam2matting` |
| **4. CorridorKey 2.0** | Corridor Digital | **绿/蓝幕原生线性解混神经抠像**<br>在 Scene-Linear 空间直接解算 16-bit 发丝 Alpha 与去溢色解混前景 EXR（可选 `--alpha_only` 仅输出 Alpha PNG），内建内存 ARRI LogC 秒级直解 | 全帧/首帧 BiRefNet 人物锁定或 Roto 引导 | `workarea/roto/corridorkey` |
| **5. Depth Pro / RVM** | Apple / CVPR 2022 | **UE5 AI 测距守护进程 & 抠像保底引擎**<br>`Depth Pro` 供 UE5 一键算实拍距离；`RVM (ResNet50)` 为无 BiRefNet 时的静默引导保底 | 后台自动触发 | UE5 测距 / `ai_rvm_matte` |

---

## ✨ 核心技术特性 (Key Technical Features)

* **零代理直解 ARRI AlexaV3LogC**：支持直接读取 Nuke 实拍 DPX/EXR/JPG 灰片在内存中无损转 Linear/sRGB 推理，跳过 Nuke 缓慢序列导出。
* **16-bit 无损发丝 Alpha + 多线程流式直写**：全引擎统一输出 16-bit 灰度 PNG（Eliminates 8-bit banding），CorridorKey 2.0 支持可选 `--alpha_only` 模式或 `Alpha + 解混前景 EXR` 6 线程直写。
* **自定义引导锚点与双向传播**：支持任意帧号作为人像入画引导帧，一键预览或向前/向后双向全片传播。
* **纯离线便携、严密防冲突**：内置相对路径配置与 DLL 预加载，完全隔离 Nuke 的 `PYTHONPATH`/`OCIO`/`QT_PLUGIN_PATH`。

---

## 📂 仓库目录结构 (Directory Structure)

遵循**代码与大体积二进制产物分离**原则，Git 仓库仅托管轻量源码，运行环境与大体积权重通过 **GitHub Releases** 分发：

```text
AI_VFX_Pipeline_Suite/
├── birefnet/                                # [引擎 1] BiRefNet-dynamic / HR-Matting
│   ├── models/BiRefNet_dynamic-matting/     # (Release 权重包) model.safetensors + 模型文件
│   ├── models/BiRefNet_HR-matting/          # (Release 权重包) model.safetensors + 模型文件
│   └── run_birefnet_cli.py
├── matanyone2/                              # [引擎 2] MatAnyone 2 (CVPR 2026)
│   ├── pretrained_models/matanyone2.pth     # (Release 权重包)
│   └── run_matanyone2_cli.py
├── sam2matting/                             # [引擎 3] SAM2Matting (ECCV 2026)
│   ├── checkpoints/                         # (Release 权重包) SAM2.1Base+.pt & Tiny.pt
│   └── run_sam2matting_cli.py
├── corridorkey/                             # [引擎 4] CorridorKey 2.0 绿/蓝幕解混
│   ├── weights/                             # (Release CorridorKey包) corridorkey_v2.safetensors 等
│   ├── vfms/                                # (Release CorridorKey包) C-RADIOv4-SO400M, MoGe, RVM
│   └── run_corridorkey_cli.py
├── depth_pro/                               # [引擎 5] Apple Depth Pro (UE5 测距)
│   └── checkpoints/depth_pro.pt             # (Release 权重包)
├── rvm/                                     # [保底引擎] Robust Video Matting
│   └── models/rvm_resnet50.pth              # (Release 权重包)
├── python_embeded/                          # (Release 运行环境包) Python 3.12 + PyTorch + CUDA 沙盒
├── suite_common.py                          # 统一 I/O、LogC 解码、BiRefNet 引导、16-bit PNG 输出核心
└── 一键注册AI引擎环境(双击运行).bat           # 环境绑定与 LL_AI_SUITE_ROOT 注册脚本
```

---

## 🚀 工作站首次部署指南 (Workstation Setup)

在新工作站只需执行一次以下 **3 步部署**，即可完全免配置直接运行（后续日常更新只需 GitHub Desktop `Pull`）：

1. **克隆双端仓库**：
   ```bat
   git clone https://github.com/LiangLiangVFX/AI_VFX_Pipeline_Suite.git
   git clone https://github.com/LiangLiangVFX/VFX_Pipeline_CamSync.git
   ```
2. **下载并解压 Release 环境与模型分卷包**：
   * 前往本仓库 **[Releases 页面](https://github.com/LiangLiangVFX/AI_VFX_Pipeline_Suite/releases)** 下载全部 3 组包（适配 GitHub 单文件 2GB 限制，多卷压缩时全选或右键 `.7z.001` 使用 7-Zip 解压）：
     1. **`01_AI_Env_Runtime.7z.001 ~ ...`**（便携 Python + PyTorch/CUDA/OIIO/PyAV/utils3d 运行环境）
     2. **`02_AI_Models_Matting_DepthPro.7z.001 ~ ...`**（BiRefNet dynamic+HR、MatAnyone 2、SAM2Matting Base+/Tiny、RVM、Depth Pro 权重）
     3. **`03_AI_Models_CorridorKey2.7z.001 ~ ...`**（CorridorKey 2.0 主权重 + C-RADIOv4 + MoGe + RVM 基座文件）
   * **全部直接解压覆盖到 `AI_VFX_Pipeline_Suite` 根目录**（压缩包内自带正确目录层级 `python_embeded/`、`corridorkey/`、`birefnet/` 等，新电脑也可支持纯离线使用）。
3. **双击运行一键注册脚本**：
   * 双击运行 `AI_VFX_Pipeline_Suite\一键注册AI引擎环境(双击运行).bat`（自动校验并注册 `LL_AI_SUITE_ROOT`）。
   * 进入 `VFX_Pipeline_CamSync\Nuke\NukeWorkflowTool\`，双击运行 **`一键安装(双击运行).bat`** 即可在 Nuke 与 UE5 中使用！

---

## 👨‍💻 作者与致谢 (Author & Acknowledgements)

* **Author**: **LiangLiangArtist** (`LiangLiangVFX`) | Contact: `liangliangvfx@gmail.com`
* **Frontend Pipeline Repo**: [VFX_Pipeline_CamSync](https://github.com/LiangLiangVFX/VFX_Pipeline_CamSync)
* **Algorithm References**:
  * [CorridorKey](https://github.com/nikopueringer/CorridorKey) | [MatAnyone 2 (CVPR 2026)](https://github.com/pq-yang/MatAnyone2) | [SAM2Matting (ECCV 2026)](https://github.com/FudanCVL/SAM2Matting) | [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | [Depth Pro](https://github.com/apple/ml-depth-pro) | [RVM](https://github.com/PeterL1n/RobustVideoMatting)
