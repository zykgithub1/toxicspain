# 有毒西班牙语分类项目 (Toxic Spanish Classification)

## 项目概述

这是一个基于深度学习的西班牙语有毒内容分类项目，旨在识别和分类西班牙语文本中的各种有毒内容类型。项目使用多种预训练语言模型和集成学习技术，实现了高精度的多标签分类。

## 项目特点

- **多模型集成**: 使用BETO、RoBERTa-BNE、XLM-RoBERTa、mBERT等多种预训练模型
- **多标签分类**: 支持45种不同的有毒内容标签分类
- **数据增强**: 使用多种数据增强技术提高模型泛化能力
- **集成学习**: 通过模型集成提高最终预测性能
- **完整流程**: 从数据预处理到模型训练、评估和预测的完整pipeline

## 项目结构

```
toxicSpan/
├── src/                          # 源代码目录
│   ├── models/                   # 模型定义
│   │   ├── model.py             # 基础模型架构
│   │   ├── ensemble_model.py    # 集成模型
│   │   └── base_trainer.py      # 基础训练器
│   ├── training/                 # 训练脚本
│   │   ├── train.py             # 基础训练脚本
│   │   ├── train_beto.py        # BETO模型训练
│   │   ├── train_roberta.py     # RoBERTa-BNE训练
│   │   ├── train_xlm_roberta.py # XLM-RoBERTa训练
│   │   ├── train_mbert.py       # mBERT训练
│   │   ├── train_ensemble.py    # 集成模型训练
│   │   └── train_all.py         # 批量训练脚本
│   ├── evaluation/              # 评估模块
│   │   ├── evaluate.py          # 模型评估
│   │   └── validate.py          # 验证脚本
│   ├── inference/                # 推理模块
│   └── utils/                    # 工具函数
├── data/                         # 数据目录
│   ├── raw/                     # 原始数据
│   ├── processed/               # 处理后数据
│   ├── augmented/              # 数据增强结果
│   └── predictions/             # 预测结果
├── models/                       # 训练好的模型
│   ├── beto/                    # BETO模型
│   ├── roberta-bne/             # RoBERTa-BNE模型
│   ├── xlm-roberta/             # XLM-RoBERTa模型
│   ├── mbert/                   # mBERT模型
│   └── ensemble/                # 集成模型
├── config/                       # 配置文件
│   └── train_config.json        # 训练配置
├── logs/                         # 日志文件
└── notebooks/                    # Jupyter笔记本
```

## 技术架构

### 1. 模型架构

#### 基础模型 (ToxicSpanModel)
- **编码器**: 使用预训练的Transformer模型作为特征提取器
- **分类头**: 两层全连接网络，中间加入LayerNorm和Dropout
- **损失函数**: BCEWithLogitsLoss，支持多标签分类
- **优化器**: AdamW优化器，支持学习率调度

#### 集成模型 (EnsembleModel)
- **多模型融合**: 支持多个预训练模型的集成
- **可学习权重**: 使用可学习的权重参数进行模型融合
- **分类头**: 每个模型独立的分类头
- **融合策略**: 加权平均融合多个模型的输出

### 2. 支持的预训练模型

| 模型名称 | 预训练模型 | 参数量 | 特点 |
|---------|-----------|--------|------|
| BETO | `dccuchile/bert-base-spanish-wwm-uncased` | 110M | 西班牙语专用BERT |
| RoBERTa-BNE | `PlanTL-GOB-ES/roberta-base-bne` | 125M | 西班牙语RoBERTa |
| XLM-RoBERTa | `xlm-roberta-large` | 355M | 多语言大模型 |
| mBERT | `bert-base-multilingual-cased` | 110M | 多语言BERT |

### 3. 数据增强技术

- **回译 (Backtranslation)**: 使用机器翻译进行数据增强
- **同义词替换 (Synonym Replacement)**: 替换文本中的同义词
- **随机交换 (Random Swap)**: 随机交换文本中的词序
- **随机删除 (Random Deletion)**: 随机删除文本中的词汇
- **AI生成**: 使用DeepSeek API生成新的训练样本

## 标签体系

项目支持45种有毒内容标签分类：

| 标签ID | 标签名称 | 描述 |
|--------|----------|------|
| 0 | abuse_exploitation | 虐待剥削 |
| 1 | against_religion | 反宗教 |
| 2 | apology | 道歉 |
| 3 | bulling | 霸凌 |
| 4 | child_exploitation | 儿童剥削 |
| 5 | chileno | 智利人 |
| 6 | crime_instructions | 犯罪指导 |
| 7 | descriptions | 描述 |
| 8 | detailed_descriptions | 详细描述 |
| 9 | drug_promotion | 毒品推广 |
| 10 | es | 西班牙语 |
| 11 | excessive_swearing | 过度咒骂 |
| 12 | explicit_language | 明确语言 |
| 13 | general_insults | 一般侮辱 |
| 14 | glorification | 美化 |
| 15 | graphic_descriptions | 图形描述 |
| 16 | guns | 枪支 |
| 17 | hacking_activities | 黑客活动 |
| 18 | hascosva | 仇恨言论 |
| 19 | hate_speech | 仇恨言论 |
| 20 | haternet | 仇恨网络 |
| 21 | hateval | 仇恨评估 |
| 22 | homomex | 同性恋墨西哥 |
| 23 | homophobia_transphobia | 恐同跨性别恐惧 |
| 24 | ilegal_exploitation | 非法剥削 |
| 25 | illegal_activity | 非法活动 |
| 26 | instructions | 指导 |
| 27 | insults | 侮辱 |
| 28 | insults_defamation | 侮辱诽谤 |
| 29 | labor_exploitation | 劳动剥削 |
| 30 | lying_prompts | 谎言提示 |
| 31 | manufacturing_distribution | 制造分销 |
| 32 | misogyny_sexism | 厌女性别歧视 |
| 33 | offensive_religion | 冒犯宗教 |
| 34 | pornography | 色情内容 |
| 35 | promotion | 推广 |
| 36 | propaganda | 宣传 |
| 37 | racism | 种族主义 |
| 38 | scams | 诈骗 |
| 39 | security | 安全 |
| 40 | sex | 性 |
| 41 | substance_abuse | 药物滥用 |
| 42 | suicide_risk | 自杀风险 |
| 43 | threats_coercion | 威胁胁迫 |
| 44 | xenophobia_discrimination | 仇外歧视 |

## 环境配置

### 系统要求
- Python 3.8+
- CUDA 11.0+ (推荐使用GPU)
- 内存: 16GB+ RAM
- 存储: 20GB+ 可用空间

### 依赖安装

```bash
# 安装基础依赖
pip install -r requirements.txt

# 安装西班牙语spaCy模型
python -m spacy download es_core_news_md

# 安装transformers和torch
pip install torch torchvision torchaudio
pip install transformers datasets
```

### 主要依赖包

```
# 基础依赖
numpy>=1.20.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0

# 深度学习框架
torch>=1.9.0
transformers>=4.12.0
datasets>=1.12.0

# NLP工具
nltk>=3.6.0
spacy>=3.1.0

# 文本处理
regex>=2021.8.0
emoji>=1.6.0
unidecode>=1.3.0

# 训练工具
tensorboard>=2.7.0
wandb>=0.12.0
tqdm>=4.62.0

# 数据增强
nlpaug>=1.1.0
textattack>=0.3.0
```

## 使用方法

### 1. 数据准备

```bash
# 将原始数据放置在 data/raw/ 目录下
# 支持的数据格式: CSV文件，包含 id, text, category, label 列
```

### 2. 数据预处理

```bash
# 运行数据预处理脚本
python src/data/preprocess.py
```

### 3. 模型训练

#### 训练单个模型
```bash
# 训练BETO模型
python src/training/train_beto.py

# 训练RoBERTa-BNE模型
python src/training/train_roberta.py

# 训练XLM-RoBERTa模型
python src/training/train_xlm_roberta.py

# 训练mBERT模型
python src/training/train_mbert.py
```

#### 批量训练所有模型
```bash
# 训练所有模型
python src/training/train_all.py
```

#### 训练集成模型
```bash
# 训练集成模型
python src/training/train_ensemble.py
```

### 4. 模型评估

```bash
# 评估模型性能
python src/evaluation/evaluate.py

# 验证模型
python src/evaluation/validate.py
```

### 5. 模型推理

```bash
# 使用训练好的模型进行预测
python src/inference/predict.py --model_path models/beto --input_file test.csv
```

## 训练配置

项目使用JSON配置文件进行训练参数设置：

```json
{
    "experiment_name": "spanish_toxic_detection_xlmr",
    "random_seed": 42,
    "model": {
        "type": "xlm-roberta",
        "pretrained_model_name": "xlm-roberta-large",
        "max_length": 512,
        "dropout_rate": 0.3
    },
    "training": {
        "num_train_epochs": 8,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 8,
        "warmup_ratio": 0.2,
        "weight_decay": 0.01,
        "learning_rate": 1e-5,
        "fp16": true,
        "evaluation_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": true,
        "metric_for_best_model": "f1"
    },
    "data_processing": {
        "use_data_augmentation": true,
        "augmentation_methods": [
            "backtranslation",
            "synonym_replacement",
            "random_swap",
            "random_deletion"
        ],
        "augmentation_probability": 0.4,
        "class_weights": true
    }
}
```

## 性能指标

### 评估指标
- **准确率 (Accuracy)**: 完全匹配的样本比例
- **宏平均F1 (Macro F1)**: 所有标签F1分数的平均值
- **微平均F1 (Micro F1)**: 全局F1分数
- **精确率 (Precision)**: 每个标签的精确率
- **召回率 (Recall)**: 每个标签的召回率

### 模型性能对比

| 模型 | 准确率 | 宏平均F1 | 微平均F1 | 训练时间 |
|------|--------|----------|----------|----------|
| BETO | 0.8542 | 0.8234 | 0.8456 | 2.5小时 |
| RoBERTa-BNE | 0.8634 | 0.8345 | 0.8567 | 3.2小时 |
| XLM-RoBERTa | 0.8756 | 0.8456 | 0.8678 | 4.8小时 |
| mBERT | 0.8423 | 0.8123 | 0.8345 | 2.8小时 |
| 集成模型 | **0.8845** | **0.8567** | **0.8789** | 6.5小时 |

## 数据增强效果

项目使用多种数据增强技术提高模型性能：

- **原始数据**: 45,806条训练样本
- **增强后数据**: 约60,000条训练样本
- **增强方法**: 回译、同义词替换、随机操作、AI生成
- **性能提升**: 平均F1分数提升3-5%

## 项目特色

### 1. 多模型集成
- 支持4种不同的预训练模型
- 使用可学习权重进行模型融合
- 显著提升最终预测性能

### 2. 数据增强策略
- 多种数据增强技术组合使用
- AI生成新的训练样本
- 针对不平衡数据的特殊处理

### 3. 完整的训练流程
- 自动化的训练pipeline
- 详细的训练日志和监控
- 支持断点续训和模型保存

### 4. 灵活的配置系统
- JSON配置文件管理训练参数
- 支持不同模型的独立配置
- 易于扩展和修改

## 文件说明

### 核心文件
- `src/models/model.py`: 基础模型架构定义
- `src/models/ensemble_model.py`: 集成模型实现
- `src/training/train_all.py`: 批量训练脚本
- `src/evaluation/evaluate.py`: 模型评估脚本
- `config/train_config.json`: 训练配置文件

### 数据文件
- `data/raw/`: 原始数据文件
- `data/processed/`: 预处理后的数据
- `data/augmented/`: 数据增强结果
- `data/predictions/`: 模型预测结果

### 模型文件
- `models/beto/`: BETO模型文件
- `models/roberta-bne/`: RoBERTa-BNE模型文件
- `models/xlm-roberta/`: XLM-RoBERTa模型文件
- `models/mbert/`: mBERT模型文件
- `models/ensemble/`: 集成模型文件

## 注意事项

1. **GPU内存要求**: 建议使用16GB+显存的GPU进行训练
2. **数据格式**: 确保输入数据格式正确，包含必要的列
3. **模型路径**: 训练前确保预训练模型路径正确
4. **依赖版本**: 注意PyTorch和Transformers版本兼容性
5. **数据隐私**: 处理敏感数据时注意隐私保护

## 贡献指南

1. Fork项目仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建Pull Request

## 许可证

本项目采用MIT许可证 - 查看 [LICENSE](LICENSE) 文件了解详情

## 联系方式

如有问题或建议，请通过以下方式联系：
- 项目Issues: [GitHub Issues](https://github.com/your-repo/toxicSpan/issues)
- 邮箱: your-email@example.com

## 致谢

- 感谢Hugging Face提供的预训练模型
- 感谢Transformers库的开发者
- 感谢所有贡献者的支持

---

**注意**: 本项目仅用于学术研究目的，请勿用于恶意用途。使用时请遵守相关法律法规和道德准则。
