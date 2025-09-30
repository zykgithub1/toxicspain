import pandas as pd
import json
import os

# 路径配置
csv_path = "/home/yikai/workspa/toxicSpan/data/processed/train_final.csv"
label_stats_path = "/home/yikai/workspa/toxicSpan/data/analysis/label_stats.json"
labels_to_augment_path = "/home/yikai/workspa/toxicSpan/data/analysis/labels_to_augment.json"

# 1. 读取数据
df = pd.read_csv(csv_path)

# 2. 统计每个label的数量
label_counts = df['label'].value_counts().to_dict()

# 3. 保存label_stats.json
with open(label_stats_path, 'w', encoding='utf-8') as f:
    json.dump(label_counts, f, ensure_ascii=False, indent=2)
print(f"已生成 {label_stats_path}")

# 4. 生成labels_to_augment.json
TARGET = 2500  # 你可以根据需要修改目标数量
labels_to_augment = []
for label, count in label_counts.items():
    if count < TARGET:
        labels_to_augment.append({
            "label": label,
            "current_count": count,
            "needed_count": TARGET - count
        })

# 按需补充排序（可选）
labels_to_augment = sorted(labels_to_augment, key=lambda x: x['needed_count'], reverse=True)

# 5. 保存labels_to_augment.json
with open(labels_to_augment_path, 'w', encoding='utf-8') as f:
    json.dump(labels_to_augment, f, ensure_ascii=False, indent=2)
print(f"已生成 {labels_to_augment_path}")
