# 输入、GT 与评估

## 缓存证据接口

`scripts/infer.py --evidence ...` 读取可信的 tensor-only PyTorch 字典，保留 batch 维度 1：

| key | shape | 说明 |
|---|---|---|
| `p` | `[1,1,512,512]` | DINOv3 空间变化概率 |
| `sam` | `[1,Q,512,512]` | 双时相查询最大语义响应 |
| `x` | `[1,2,Q,24,48,48]` | 查询可分离证据 |
| `fa`,`fb` | 各 `[1,64,36,36]` | 投影后的 SAM3 视觉特征 |
| `adapted_priors` | `[1,2,512,512]` | NL1、ND2 连续概率，顺序固定 |

概率键在 [0,1]，所有输入值必须有限。推理不读取 GT。官方整理验证使用旧输入证据与新版 DINOv3 空间替换，已在五个数据集各一个样本上逐位复现最终归档结果。

原图入口和五套文本预设位于 `configs/queries/`。预设词表是证据生成配置，**不触发按数据集切换模型**。SECOND 中 grass 的 SAM 响应对应 grass/cropland 并集；其余六类顺序保持固定。SC-SCD 的原始语义 ID 0 表示 bareland，不能当作背景删除。DSIFN 使用原实验的复合目标查询，不是任意变化的通用语义 GT。

## GT 的含义

- **SECOND：** 六个查询依次为 grass、ground、tree、water、building、playground。两时相语义标签先按 SECOND RGB 色表解码，变化有效区为两个端点标签均非零；查询 GT 为该变化有效区与“任一端点属于查询类别”的交集。
- **SC-SCD：** 使用独立 GT_CD 的变化区域，并与 GT_T1 / GT_T2 任一端点类别相交。七类依次为 bareland、water、building、structure、farmland、vegetation、road。
- **LEVIR-CD / WHU-CD：** building 查询掩膜与建筑变化二元 GT 计算前景指标。
- **DSIFN：** 注册的复合目标查询输出与相应二元 GT 比较。不能由该二元 GT 推断 building、tree、water 等各语义类别的独立准确率。

语义查询之间可以重叠，一次 land-cover 转换可同时对应前类和后类。彩色展示时的优先级渲染不参与数值评估，也不能替代独立查询掩膜。

## 计算方法

对每个查询在全测试集累计 TP、FP、FN：

`Precision=TP/(TP+FP)`，`Recall=TP/(TP+FN)`，`F1=2TP/(2TP+FP+FN)`，`IoU=TP/(TP+FP+FN)`。

query mIoU 是**各查询全测试集 IoU 的算术平均**，不是每张图 IoU 的平均。二元数据集取单一前景查询的 F1/IoU，不把大量 TN 加入前景 IoU。分母为零按 0 处理，与归档计数代码一致。这里的 query mIoU 与普通互斥分割 mIoU/SeK 不可直接混用。

## 评估命令

预测文件为 `scripts/infer.py` 输出的 `prediction.npz`。将已正确映射的 GT 写为 NPZ：`query` 是布尔 `[Q,H,W]`，可选 `valid` 是有效区掩膜。这里明确要求语义 GT，不从二元标签臆造类别。

清单中的路径相对于清单所在目录：

```json
{
  "dataset": "LEVIR-CD",
  "split": "test",
  "query_ids": ["building"],
  "samples": [
    {"id": "sample_001", "prediction": "pred/sample_001/prediction.npz", "ground_truth": "gt/sample_001.npz"}
  ]
}
```

```bash
python scripts/evaluate.py --manifest data/test_manifest.json --output outputs/evaluation.json
```

不要直接把旧仓库中 `np.packbits` 压缩后的 `query` 当作新接口的布尔掩膜；旧格式需要先解包。新推理 NPZ 已保存未压位布尔数组。

## 已有结果与本次验证的区别

`results/final_metrics.json` 取自真实归档全量 `summary.json`，保留来源文件 SHA-256。新代码的迁移验证只有五个缓存样本和一个原图样本，具体范围在 `results/release_validation.json`；没有把小样本验证当作再次全量复现。
完整数据、人工标签和缓存没有复制进 Git。重新执行全量实验时需要重新准备相同划分、同名影像、原语义标签映射与查询配置，并先检查缓存生成的一致性。
