import os
import pandas as pd
import numpy as np
from sklearn.utils import shuffle

def merge_and_shuffle_data():
    """
    合并原始训练数据和增强数据，并打乱顺序
    """
    # 设置文件路径
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    original_file = os.path.join(base_dir, 'data', 'raw', 'train.csv')
    augmented_file = os.path.join(base_dir, 'data', 'augmented', 'augmented_only.csv')
    output_file = os.path.join(base_dir, 'data', 'processed', 'train_final.csv')
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # 读取数据
    print("读取数据集...")
    original_df = pd.read_csv(original_file)
    augmented_df = pd.read_csv(augmented_file)
    
    print(f"原始数据集大小: {len(original_df)} 条")
    print(f"增强数据集大小: {len(augmented_df)} 条")
    
    # 统计原始数据集中每个标签的数量
    print("\n原始数据集标签分布:")
    original_label_counts = original_df['label'].value_counts()
    for label, count in original_label_counts.items():
        print(f"{label:<30} {count:>8}")
    
    # 统计增强数据集中每个标签的数量
    print("\n增强数据集标签分布:")
    augmented_label_counts = augmented_df['label'].value_counts()
    for label, count in augmented_label_counts.items():
        print(f"{label:<30} {count:>8}")
    
    # 合并数据集
    print("\n合并数据集...")
    combined_df = pd.concat([original_df, augmented_df], ignore_index=True)
    
    # 打乱顺序
    print("打乱数据顺序...")
    shuffled_df = shuffle(combined_df, random_state=42)
    
    # 重新设置索引
    shuffled_df.reset_index(drop=True, inplace=True)
    
    # 重新生成id列
    shuffled_df['id'] = range(len(shuffled_df))
    
    # 统计合并后的数据集中每个标签的数量
    print("\n合并后的数据集标签分布:")
    final_label_counts = shuffled_df['label'].value_counts()
    for label, count in final_label_counts.items():
        print(f"{label:<30} {count:>8}")
    
    # 保存结果
    shuffled_df.to_csv(output_file, index=False)
    print(f"\n最终数据集已保存到: {output_file}")
    print(f"总数据量: {len(shuffled_df)} 条")
    
    # 验证数据完整性
    print("\n数据完整性验证:")
    print(f"原始数据 + 增强数据 = {len(original_df) + len(augmented_df)} 条")
    print(f"合并后的数据 = {len(shuffled_df)} 条")
    if len(shuffled_df) == len(original_df) + len(augmented_df):
        print("✓ 数据完整性验证通过")
    else:
        print("! 警告：数据量不匹配，请检查")

if __name__ == "__main__":
    merge_and_shuffle_data() 