# 最终系统权重

本目录的权重清单对应 **V3J_both_context**。10 个文件约 4.46 GiB，均为运行最终完整系统所需的组成部分，不包含候选版本或历史 epoch。

| 文件 | 作用 |
|---|---|
| `verifier.pt` | 三轮递减＋学习式吸收接受验证器，epoch 16 |
| `context_gate.pt` | 74 维证据输入的上下文门控，epoch 9 |
| `cach_dinov3.pt` | 最终 DINOv3 CACH 空间头 |
| `expert_levir.pt` | 冻结 NL1 专家，包含其适配器与解码器 |
| `expert_dsifn.pt` | 冻结、清理后重新训练的 ND2 专家 |
| `sam_projection.pt` | SAM3 稠密特征的固定投影矩阵 |
| `dinov3.safetensors` | DINOv3 ViT-B/16 LVD1689M 骨干 |
| `dinov2.pth` | 两个专家使用的 DINOv2 ViT-B/14 骨干 |
| `sam3.pt` | SAM3 基础模型 |
| `remoteclip.pt` | RemoteCLIP ViT-B/32 基础模型 |

`manifest.json` 记录文件大小、分发文件 SHA-256 和原 checkpoint SHA-256。
本项目训练的五个最终头已剥离优化器、随机状态和训练历史；导出前后逐 tensor 检查完全相同。

Git 仅收录本说明和清单。请从项目作者取得前六个文件，另按各基础模型的原始获取条件准备其余四个权重。按表中名称放入 `weights/`，然后在仓库根目录运行 `python scripts/check_assets.py`。基础模型的上游入口见 [Seg2Change](https://github.com/yogurts-sy/Seg2Change/tree/4d2d8146fb4bc00eef9cb4b37eedb9d3d58b50f3)。
