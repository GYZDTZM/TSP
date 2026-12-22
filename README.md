# Temporal Semantic Pruning (TSP)

[English quick start](README_EN.md) · [模型与监督设置](docs/MODEL_CARD.md) · [评估协议](docs/EVALUATION.md) · [权重说明](weights/README.md)

TSP detects changes associated with user-specified text queries in a pair of aligned remote sensing images.

本仓库提供开放词汇遥感变化检测方法 TSP。
输入两张配准的双时相影像和用户指定的文本查询，输出每个查询对应的独立变化掩膜。

模型包含 DINOv3 空间分支、三轮递减与吸收式接受验证器、上下文选择门。各数据集使用相同验证器、门控和阈值。

**权重需另行准备。** Git 仓库包含源码、配置和校验清单。完整推理需要的权重或投影文件，作者会于论文发表后放出。

## 文件导航

| 路径 | 内容 |
|---|---|
| `src/tsp/` | 验证器、门控、证据提取、推理、训练损失和指标 |
| `scripts/` | 原图推理、缓存推理、评估、继续训练和资产检查 |
| `configs/` | 固定阈值、可配置路径、五个数据集的查询词表、原训练配置 |
| `weights/` | 仅最终系统所需的 10 个权重/投影文件；Git 只收录清单 |
| `external/` | 固定版本的第三方依赖；Git 只收录清单和说明 |
| `patches/` | 对依赖的运行兼容和路径配置补丁 |
| `docs/` | 方法、监督资源、评估协议、训练说明和发布说明 |

## 安装与检查

已验证环境为 Python 3.9.25、PyTorch 2.4.1+cu121、torchvision 0.19.1+cu121。
完整依赖版本保存在 [environment/validated_versions.json](environment/validated_versions.json)。原图推理需要 NVIDIA CUDA；缓存证据上的验证器和门控支持 CPU。

在已安装匹配版本 PyTorch 和 torchvision 的环境中执行以下命令。

```bash
git clone https://github.com/GYZDTZM/TSP.git
cd TSP
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python scripts/setup_external.py
```

按 [清单](weights/manifest.json) 将权重放入 `weights/` 后执行以下检查。

```bash
python scripts/check_assets.py
python -m unittest discover -s tests -v
```

首次运行 `setup_external.py` 需要网络以获取固定版本的第三方依赖。推理只读取本地模型。没有权重时仍可运行单元测试，依赖验证器权重的两项检查会自动跳过。

## 原图＋自定义语义查询

当前验证过的入口接受 **512×512、已配准的 RGB 影像对**，不自动缩放或切块改变实验协议。
编辑 [examples/queries.json](examples/queries.json)：每个查询包含 ID、SAM3 提示词组和 RemoteCLIP 提示词组；辅助词表用于提供参照证据。添加查询后，无须修改网络输出通道或重新训练分类头。

```bash
python scripts/infer.py --image-a path/to/T1.png --image-b path/to/T2.png --queries examples/queries.json --output outputs/custom_query --save-evidence
```

结果包括 `query_00.png` 等二值掩膜、`prediction.npz`、查询顺序及配置清单。NPZ 保存最终结果、直接组合、验证结果、三轮响应、吸收态与门分数，便于制作机制图。查询之间允许重叠，不强制 argmax。

门分数仅在两条分支不一致的像素上有意义，其余位置保存 NaN。吸收态有两次更新：第 1、2 轮后更新；第 3 轮直接读出最终响应，**没有额外训练的第 3 次接受步骤**。

## 缓存证据重放

上面的命令通过 `--save-evidence` 保存了当前图像对的证据，可直接在 CPU 上重放。每次运行请指定新的输出目录。

```bash
python scripts/infer.py --evidence outputs/custom_query/evidence.pt --queries examples/queries.json --device cpu --output outputs/replay
```

缓存结构、GT 定义和评估命令见 [EVALUATION.md](docs/EVALUATION.md)。继续训练和门控重训见 [TRAINING.md](docs/TRAINING.md)。


## 发布范围

代码组织和验证范围见 [发布说明](docs/RELEASE.md)。上游模型、第三方源码和补丁的来源见 [第三方说明](THIRD_PARTY_NOTICES.md)。
