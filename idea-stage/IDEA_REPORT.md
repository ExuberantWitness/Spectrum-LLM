# Idea Report: Spectrum-LLM vs SpectrumFM Few-Shot AMC Comparison

## Core Claim

> 在 10 样本/类的情况下，Spectrum-LLM 达到 SpectrumFM 用 1000 样本/类才能达到的精度——证明大模型视觉先验对频谱认知的根本性价值。

## Why Few-Shot AMC is the Right Metric

| 候选指标 | 赢面 | 说服力 | 判断 |
|----------|------|--------|------|
| Full-shot AMC accuracy | 低 | 高 | 数据量碾压，放弃 |
| **少样本 AMC accuracy (10-100 shots/class)** | **高** | **高** | **主推** |
| 极低 SNR 精度 | 中 | 中 | 备选 |
| 收敛速度 | 高 | 低 | 鸡肋 |
| 跨域迁移 | 高 | 中 | 加分项 |

**结构性优势分析：**
1. VLM 在亿级图像上预训练，识别 spectrogram 模式是"迁移"而非"从零学"
2. SpectrumFM 是 IQ 域从头预训练，数据稀缺时预训练优势大幅缩水
3. Qwen2.5-VL (3.8B) 的先验知识量级远大于 SpectrumFM（~数十M）
4. SpectrumFM 论文自己测了 10%/20%/30%/100% 数据曲线——它愿意比的赛道

## Competitor Profile: SpectrumFM

| 项目 | SpectrumFM | Spectrum-LLM (ours) |
|------|-----------|---------------------|
| **架构** | Conformer (16层, d=256) | Qwen2.5-VL (36层, 3.8B) |
| **参数量** | ~数十M | 3.8B (LoRA 训练 74M) |
| **预训练数据** | RML2018 + TechRec (~25GB) | 亿级图像+文本 |
| **输入域** | IQ (amplitude+phase 序列) | Spectrogram 图像 |
| **AMC 评估** | RML2016.10A (11类) | 需适配 RML2016.10A |
| **Few-shot** | 10% 数据≈2200样本 | 待测 |
| **Full-shot F1** | 66.2% | 待测 |

## Experimental Design

### Dataset: RadioML 2016.10A

- 11 modulation classes, 220K samples total
- Each (class, SNR): 1000 samples
- SNR: -20 to +18 dB, step 2 dB
- Standard split: 80/20 stratified
- Input: IQ 2×128 → convert to spectrogram for our model

### Few-Shot Protocol

| Shots/class | 训练样本 | 说明 |
|-------------|---------|------|
| 1 | 11 | 极端 few-shot |
| 5 | 55 | |
| 10 | 110 | **关键对比点** |
| 50 | 550 | |
| 100 | 1100 | |
| 500 | 5500 | |
| Full (800) | ~8800 | 80% of 11K (每类每SNR 800) |

**注意**: shots 是指每个调制类的总训练样本数（跨 SNR 均匀采样），不是每个 SNR。

### Metrics

1. **Overall Accuracy**: 所有 SNR 下的平均分类准确率
2. **High-SNR Accuracy**: SNR ≥ 0 dB 下的准确率
3. **Per-SNR Curve**: 每个 SNR level 的准确率
4. **Per-Class Accuracy**: 每种调制类型的准确率
5. **数据效率比**: 达到 SpectrumFM full-shot 66.2% 所需的训练样本数

### Implementation Plan

#### 1. 数据准备: RadioML 2016.10A → Spectrogram
- 下载 RML2016.10A (pickle 格式)
- IQ 2×128 → STFT spectrogram (128×128 或 256×256 RGB)
- 按 (class, SNR) 组织为标准目录结构

#### 2. Few-Shot 数据子采样
- 从训练集中按 shots/class 随机采样
- 确保每个 SNR 均匀覆盖
- 多个随机种子取平均

#### 3. Spectrum-LLM 适配
- 简化 SFT 数据构建：单信号分类（无 bbox）
- 修改 system prompt：分类任务而非检测任务
- 修改 evaluate.py：纯分类准确率（无 IoU 匹配）

#### 4. SpectrumFM 复现
- 从 GitHub 克隆 SpectrumFM
- 用其公开的预训练权重
- 在相同 few-shot 数据划分上 fine-tune
- 确保对比公平（相同数据划分、相同种子）

#### 5. 基线对比
- ResNet (from scratch)
- VGG (from scratch)
- SpectrumFM (pretrained + LoRA fine-tune)
- **Spectrum-LLM (Qwen2.5-VL + LoRA fine-tune)**

### Expected Results (Hypothesis)

```
Accuracy vs Training Data (预期)

70% ┤                          ╭─────── SpectrumFM (full)
    │                    ╭─────╯
60% ┤              ╭─────╯
    │        ╭─────╯      ╭─────── Spectrum-LLM (few-shot)
50% ┤  ╭─────╯      ╭────╯
    │──╯ SpectrumFM ╯
40% ┤  (few-shot)
    │
30% ┤
    └───┬────┬────┬────┬────┬────┬────
        1   10   50  100  500  1000  shots/class

关键叙事: Spectrum-LLM 在 10 shots 时接近 SpectrumFM 在 500+ shots 的水平
```

## Key Files to Create/Modify

1. `data/radioml_loader.py` — RadioML 2016.10A data loader + IQ→spectrogram conversion
2. `data/build_fewshot_data.py` — Few-shot subsampling + SFT data builder
3. `src/fewshot_train.py` — Few-shot LoRA training script
4. `src/fewshot_eval.py` — Pure classification evaluation (no bbox)
5. `scripts/run_fewshot_exp.sh` — Run all few-shot experiments
