import os
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

def split_dataset():
    """
    将合并后的数据集划分为训练集、验证集和测试集
    训练集:验证集:测试集 = 7:2:1
    确保每个标签在各个集合中的分布比例相近
    """
    # 设置文件路径
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    input_file = os.path.join(base_dir, 'data', 'processed', 'train_final.csv')
    output_dir = os.path.join(base_dir, 'data', 'processed')
    
    # 读取数据
    print("读取合并后的数据集...")
    df = pd.read_csv(input_file)
    print(f"总数据量: {len(df)} 条")
    
    # 显示标签分布
    print("\n原始数据集标签分布:")
    label_counts = df['label'].value_counts()
    for label, count in label_counts.items():
        print(f"{label:<30} {count:>8} ({count/len(df)*100:.2f}%)")
    
    # 首先分出测试集（10%）
    train_val_df, test_df = train_test_split(
        df, 
        test_size=0.1, 
        random_state=42,
        stratify=df['label']  # 确保标签分布一致
    )
    
    # 然后从剩余数据中分出验证集（原始数据的20%）
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.22222,  # 0.22222 of 90% ≈ 20% of total
        random_state=42,
        stratify=train_val_df['label']
    )
    
    # 保存数据集
    train_file = os.path.join(output_dir, 'train.csv')
    val_file = os.path.join(output_dir, 'val.csv')
    test_file = os.path.join(output_dir, 'test.csv')
    
    train_df.to_csv(train_file, index=False)
    val_df.to_csv(val_file, index=False)
    test_df.to_csv(test_file, index=False)
    
    # 打印统计信息
    print("\n数据集划分完成:")
    print(f"训练集: {len(train_df)} 条 ({len(train_df)/len(df)*100:.2f}%)")
    print(f"验证集: {len(val_df)} 条 ({len(val_df)/len(df)*100:.2f}%)")
    print(f"测试集: {len(test_df)} 条 ({len(test_df)/len(df)*100:.2f}%)")
    
    # 验证每个集合中的标签分布
    def print_label_distribution(name, data):
        print(f"\n{name}标签分布:")
        label_dist = data['label'].value_counts()
        for label, count in label_dist.items():
            print(f"{label:<30} {count:>8} ({count/len(data)*100:.2f}%)")
    
    print_label_distribution("训练集", train_df)
    print_label_distribution("验证集", val_df)
    print_label_distribution("测试集", test_df)
    
    print("\n数据集已保存到:")
    print(f"训练集: {train_file}")
    print(f"验证集: {val_file}")
    print(f"测试集: {test_file}")
    
    # 数据完整性验证
    print("\n数据完整性验证:")
    total_split = len(train_df) + len(val_df) + len(test_df)
    print(f"原始数据量: {len(df)}")
    print(f"划分后总数据量: {total_split}")
    if len(df) == total_split:
        print("✓ 数据完整性验证通过")
    else:
        print("! 警告：数据量不匹配，请检查")

if __name__ == "__main__":
    split_dataset() 