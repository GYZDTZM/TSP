# 训练配置与可继续训练入口

## 已交付权重的历史训练

`configs/historical_training.json` 保存最终验证器和门控的原配置摘要及原文件哈希。

最终 V3J_both 由源域 V3S 验证器初始化，再联合 SOURCE、LEVIR、DSIFN 训练。AdamW 学习率 1e-4、weight decay 1e-4、梯度裁剪 5、CUDA fp16 autocast、每域 batch 4，20 个 epoch；按验证损失选择 epoch 16，再在既定验证集校准阈值至 0.65。源域损失为 0.75×四个人工语义查询损失 + 0.25×两个弱监督查询损失；联合域权重 0.5/0.25/0.25。

门控基于固定验证器产生的 `B != T` 像素训练，标签为“验证分支在该像素是否等于 GT”。训练图每查询最多采样 2048 个分歧像素，按总体像素/采样像素数加权；验证使用全部分歧像素。四个源人工查询各权重 1/12，LEVIR、DSIFN 各 1/3。AdamW 学习率 1e-3、weight decay 1e-4、batch 32768、12 个 epoch；使用三个域的验证 F1 均值选择 epoch/阈值，最终 epoch 9、阈值 0.20。标准化均值/标准差只由训练特征确定，保存在 checkpoint 中。

## 包内训练支持范围

本仓库支持**从最终验证器继续训练**和重新训练上下文门，保留原损失与域平衡机制。完整复现早期预训练还需要源阶段初始化权重、原始训练数据和相应的训练流程，这些材料未包含在本次发布中。

空间头与专家的历史训练预算在 MODEL_CARD 中披露。本次整理未重新训练任何组件；训练工具的损失与梯度方向通过单元检查，未新跑完整训练收敛实验。

## 训练数据接口

先用 `scripts/infer.py --save-evidence` 生成图像与查询的冻结证据，再在单独文件中加入监督张量。所有证据仍保留 batch=1：

- `gt`：布尔 `[1,512,512]`，源或对应目标域二元变化 GT。
- SOURCE 额外 `manual`：布尔 `[1,4,512,512]`，顺序为 grass/ground/tree/playground；SOURCE 的六查询顺序必须是 SECOND 预设顺序。
- LEVIR 和 DSIFN 使用各自注册的单查询配置，不能用不存在的语义标签替换二元 GT。

训练清单示意如下，路径相对于清单目录；实际每个域都要有 fit 与 validation：

```json
{
  "records": [
    {"id":"source_fit_001","domain":"SOURCE","split":"fit","path":"evidence/source_fit_001.pt"},
    {"id":"source_val_001","domain":"SOURCE","split":"validation","path":"evidence/source_val_001.pt"},
    {"id":"levir_fit_001","domain":"LEVIR","split":"fit","path":"evidence/levir_fit_001.pt"},
    {"id":"levir_val_001","domain":"LEVIR","split":"validation","path":"evidence/levir_val_001.pt"},
    {"id":"dsifn_fit_001","domain":"DSIFN","split":"fit","path":"evidence/dsifn_fit_001.pt"},
    {"id":"dsifn_val_001","domain":"DSIFN","split":"validation","path":"evidence/dsifn_val_001.pt"}
  ]
}
```

清单拒绝 test 记录及 fit/validation 的相同路径，但数据组织者仍需检查同场景、重复图像和地理切块泄漏。训练读取已准备的缓存，不遍历个人目录或自动寻找数据。

## 命令

```bash
python scripts/run_logged.py --output-dir outputs/logs/finetune -- python scripts/train_verifier.py --manifest data/train_manifest.json --output outputs/finetune
python scripts/run_logged.py --output-dir outputs/logs/gate_data -- python scripts/prepare_gate.py --manifest data/train_manifest.json --verifier outputs/finetune/best_verifier.pt --tau 0.65 --output outputs/gate_data
python scripts/run_logged.py --output-dir outputs/logs/gate_fit -- python scripts/train_gate.py --fit outputs/gate_data/fit.pt --validation outputs/gate_data/validation.pt --output outputs/new_gate
```

`0.65` 是本包原验证器的固定阈值。更换验证器后应只在验证集校准该阈值，再使用校准值生成门控样本。新训练模型需要新的配置、检查点哈希和完整评估，不继承本包的归档指标。

训练输出只写入新目录；每轮保存 JSON 记录，并保留 `last.pt` 与最优权重。日志包装器另存命令、源码快照、stdout/stderr 和退出状态。大规模门控样本会占用较多 CPU/GPU 内存，原实验特征缓存另有分块管理；本包的继续训练工具为内存加载版本。
