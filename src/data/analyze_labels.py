import pandas as pd
import os
import json
from collections import Counter

def analyze_label_distribution(file_path):
    """
    分析训练集中各标签的分布情况
    
    Args:
        file_path (str): 训练集文件路径
    Returns:
        dict: 标签分布统计
    """
    print(f"正在读取文件: {file_path}")
    
    # 读取CSV文件
    df = pd.read_csv(file_path)
    
    # 初始化计数器
    label_counts = Counter()
    
    # 统计每个标签的出现次数
    for labels in df['label'].str.split(','):
        if isinstance(labels, list):  # 确保不是NaN
            label_counts.update(labels)
    
    # 转换为字典并排序
    label_stats = dict(sorted(label_counts.items(), key=lambda x: x[1], reverse=True))
    
    return label_stats

def save_label_stats(stats, output_file):
    """
    保存标签统计结果到JSON文件
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

def identify_labels_for_augmentation(stats, threshold=1000):
    """
    识别需要进行数据增强的标签
    
    Args:
        stats (dict): 标签统计结果
        threshold (int): 数量阈值
    Returns:
        list: 需要增强的标签列表
    """
    labels_to_augment = []
    for label, count in stats.items():
        if count < threshold:
            labels_to_augment.append({
                'label': label,
                'current_count': count,
                'needed_count': threshold - count
            })
    
    return sorted(labels_to_augment, key=lambda x: x['current_count'])

def main():
    # 设置文件路径
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    input_file = os.path.join(base_dir, 'data', 'raw', 'train.csv')
    stats_file = os.path.join(base_dir, 'data', 'analysis', 'label_stats.json')
    augmentation_file = os.path.join(base_dir, 'data', 'analysis', 'labels_to_augment.json')
    
    # 创建分析目录
    os.makedirs(os.path.dirname(stats_file), exist_ok=True)
    
    # 分析标签分布
    label_stats = analyze_label_distribution(input_file)
    
    # 保存统计结果
    save_label_stats(label_stats, stats_file)
    print(f"\n标签统计已保存到: {stats_file}")
    
    # 打印统计结果
    print("\n标签分布情况:")
    print("-" * 40)
    for label, count in label_stats.items():
        print(f"{label:<30} {count:>8}")
    
    # 识别需要增强的标签
    labels_to_augment = identify_labels_for_augmentation(label_stats)
    
    # 保存需要增强的标签信息
    with open(augmentation_file, 'w', encoding='utf-8') as f:
        json.dump(labels_to_augment, f, indent=2, ensure_ascii=False)
    
    print(f"\n需要进行数据增强的标签数量: {len(labels_to_augment)}")
    print(f"详细信息已保存到: {augmentation_file}")
    
    if labels_to_augment:
        print("\n需要增强的标签 (显示前10个):")
        print("-" * 60)
        print(f"{'标签':<30} {'当前数量':>8} {'需要增加':>8}")
        print("-" * 60)
        for item in labels_to_augment[:10]:
            print(f"{item['label']:<30} {item['current_count']:>8} {item['needed_count']:>8}")

if __name__ == "__main__":
    main() 