# KDD-Cup-TAAC2026-PolyRec

最新分数：0.830834
![Score0.830834](auc/0.830834.png)
![Score0.830686](auc/0.830686.png)



> 队伍名称: **PolyRec**  
> 比赛: KDD Cup 2026 - TAAC Track  
> 最佳 AUC: **0.830834** (官方基线: 0.810845, 相对提升 **+2.0%**)

让agent总结了一下我们总体作出的修改（可能有点没重点）
## 项目概述

本项目为 KDD Cup 2026 TAAC 赛道中 PolyRec 队伍的解决方案。基于官方提供的 PCVRHyFormer 基线模型，我们从**数据策略、模型架构、训练策略、评估监控**四个维度进行了系统性优化，最终 AUC 从 0.810845 提升至 0.830834。

## 目录结构

```
├── official_baseline/    # 官方基线代码 (AUC: 0.810845)
├── PolyRec/              # 我们队伍的优化代码 (AUC: 0.830834)
└── auc/                  # 分数截图
    ├── 0.830686.png
    └── 0.830834.png
```

## 核心优化总结

### 1. 数据策略优化

#### 1.1 OOT (Out-of-Time) 数据划分
- **新增** `--use_oot_split` 参数，基于时间戳范围进行训练/验证集划分，而非简单的 Row Group 比例划分
- 验证集时间区间与测试集对齐，更贴近真实评估场景，减少数据分布偏差

#### 1.2 全量数据训练
- **新增** `--full_train` 参数，在 OOT 划分启用时，可使用训练+验证全量数据进行最终模型训练
- 充分利用所有可用数据，提升模型泛化能力

#### 1.3 时间差特征 (Time Delta)
- **新增** `seq_time_deltas` 特征，计算 `log1p(dt/3600)` 作为序列时间间隔特征
- 在 `ModelInput` 中新增 `seq_time_deltas` 字段，为 Temporal Bias 提供输入
- 数据集中新增 `_buf_seq_td` 缓冲区存储时间差值

#### 1.4 时间戳过滤
- 数据集构造函数新增 `timestamp_min` / `timestamp_max` 参数，支持按时间戳范围过滤数据行
- 配合 OOT 划分实现精确的时间窗口控制

### 2. 模型架构优化

#### 2.1 Dense 特征加权融合
- **新增** `--dense_weight_fids` 参数 (默认: 62,63,64,65,66)
  - 在 user_int 和 user_dense 中同时存在的特征，用 dense 值对 int embedding 进行加权
- **新增** `--log_dense_weight_fids` 参数 (默认: 89,90,91)
  - 针对含负数的特征，先做平移 log 变换再加权，避免数值异常
- 使离散特征与连续特征的信息互补融合

#### 2.2 Temporal Bias (时间衰减偏置)
- **新增** `--use_temporal_bias` 参数，在序列注意力中引入可学习的 per-head 时间衰减偏置
- `RoPEMultiheadAttention` 新增 `temporal_bias` 参数，支持 (B, num_heads, Lq, Lk) 维度的加性偏置
- `CrossAttention` 透传 `temporal_bias` 到注意力计算
- 注意力 mask 逻辑升级为 float mask 以支持加性偏置
- 使模型能够自适应学习不同注意力头的时间衰减模式

#### 2.3 SLA (Selective Local-Attention) Mask
- **新增** `--sla_k1` 参数：SLA 局部窗口大小
- **新增** `--sla_k2` 参数：SLA 全局前缀长度
- **新增** `--sla_causal` 参数：启用因果约束
- 结合局部窗口和全局前缀的注意力机制，平衡近期行为和长期兴趣的建模

#### 2.4 feature_specs 增强
- `build_feature_specs` 返回值从 `(vocab_size, offset, length)` 扩展为 `(fid, vocab_size, offset, length)`
- 在模型构建时保留 feature_id 信息，便于 dense_weight_fids 的精确匹配

### 3. 训练策略优化

#### 3.1 BF16 混合精度训练
- **新增** `--bf16` 参数，启用 bfloat16 混合精度训练
- 需要 Ampere+ 架构 GPU 支持
- 降低显存占用，加速训练，同时保持数值稳定性

#### 3.2 训练超参数调优
| 参数 | 官方基线 | PolyRec |
|------|---------|---------|
| num_epochs | 999 (早停) | 10 |
| lr | 1e-4 | 5e-5 |
| patience | 5 | 3 |
| seed | 42 | 2020 |

- 降低学习率配合更多训练轮数，使模型更充分收敛
- 减少 patience 避免过拟合

#### 3.3 梯度裁剪改进
- 使用 `torch.nn.utils.clip_grad_norm_` 替代 `torch.nn.utils.clip_grad_norm_` 的 `foreach=False` 版本
- 避免特定 tensor shape 下的 CUDA kernel bug

#### 3.4 每轮 Epoch 保存检查点
- 在每轮 epoch 结束时保存 checkpoint，而非仅保存最佳模型
- 便于模型回溯和集成

### 4. 评估与监控优化

#### 4.1 训练指标监控
- **新增** `_log_train_metrics` 方法，实时计算并记录训练集 AUC、LogLoss
- 收集最近 2000 个 batch 的 logits 和 labels，计算：
  - `AUC/train`: 训练集 AUC
  - `LogLoss/train`: 训练集 LogLoss
  - `Prob/Mean_Pos_train_recent`: 正样本平均预测概率
  - `Prob/Mean_Neg_train_recent`: 负样本平均预测概率
  - `Prob/Margin_train_recent`: 正负样本概率差值
  - `Metrics/COPC_train_recent`: Calibration of Prediction Count
  - `Metrics/PR_AUC_train_recent`: PR-AUC

#### 4.2 梯度范数监控
- TensorBoard 新增 `Stats/Grad_Norm` 指标，监控训练稳定性

#### 4.3 验证指标增强
- `evaluate` 方法新增 `step` 和 `prefix` 参数，支持更灵活的指标记录
- 引入 `average_precision_score` (PR-AUC) 作为补充评估指标

#### 4.4 确定性训练增强
- `utils.py` 中新增 SDPA 非确定性实现禁用选项 (已注释，按需启用)
- 确保实验可复现性

### 5. 推理脚本适配

#### 5.1 新特征支持
- `infer.py` 中 `ModelInput` 构造新增 `seq_time_deltas` 字段
- `_FALLBACK_MODEL_CFG` 新增 `dense_weight_fids`、`log_dense_weight_fids`、`use_temporal_bias`、`sla_k1`、`sla_k2`、`sla_causal` 等默认值

#### 5.2 feature_specs 对齐
- `build_feature_specs` 返回值与训练脚本保持一致，包含 fid 信息
- `build_model` 中新增 `user_dense_schema_entries` 参数传递

## 快速开始

### 训练

```bash
cd PolyRec
bash run.sh
```

核心训练参数说明：
```bash
python3 train.py \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --use_oot_split \          # 启用 OOT 时间划分
    --bf16 \                   # 启用 BF16 混合精度
    --patience 3 \
    --full_train \             # 全量数据训练
    --num_epochs 10 \
    --lr 5e-5 \
    --seed 2020 \
    --dense_weight_fids "62,63,64,65,66" \      # Dense 加权特征
    --log_dense_weight_fids "89,90,91" \        # Log 变换加权特征
    --use_temporal_bias \      # 时间衰减偏置
    --sla_k1 16 \              # SLA 局部窗口
    --sla_k2 8 \               # SLA 全局前缀
    --sla_causal               # SLA 因果约束
```

### 推理

```bash
export MODEL_OUTPUT_PATH=/path/to/checkpoint
export EVAL_DATA_PATH=/path/to/test_data
export EVAL_RESULT_PATH=/path/to/output
python3 infer.py
```

## 性能对比

| 方案 | AUC | 说明 |
|------|-----|------|
| official baseline | 0.810845 | PCVRHyFormer 基础配置 |
| PolyRec | **0.830834** | 最终版本 (当前) |



## 引用

基线模型参考: PCVRHyFormer - A hybrid transformer model for post-click conversion rate prediction
