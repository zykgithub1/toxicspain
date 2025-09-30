import pandas as pd
import logging
import csv

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def read_csv_safely(file_path):
    """安全地读取CSV文件，处理可能的格式问题"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)  # 读取表头
        for row in reader:
            if len(row) > len(header):
                # 如果字段数超过预期，将多余的字段合并到最后一个字段
                row = row[:len(header)-1] + [','.join(row[len(header)-1:])]
            data.append(row)
    return pd.DataFrame(data, columns=header)

def main():
    # 读取原始训练数据
    train_file = 'data/processed/train_final.csv'
    augmented_file = 'data/augmented/augmented_only_r1_filtered.csv'
    output_file = 'data/processed/train_final_with_aug.csv'
    
    # 使用安全读取方式
    train_df = read_csv_safely(train_file)
    aug_df = read_csv_safely(augmented_file)
    
    logging.info(f"原始训练数据条数: {len(train_df)}")
    logging.info(f"增强数据条数: {len(aug_df)}")
    
    # 只提取需要的列，并按照train_final的顺序排列
    aug_df = aug_df[['text', 'label', 'category']]
    
    # 合并数据
    merged_df = pd.concat([train_df, aug_df], ignore_index=True)
    
    # 重新生成id列
    merged_df['id'] = range(1, len(merged_df) + 1)
    
    # 按照原始train_final的列顺序排列
    merged_df = merged_df[['id', 'text', 'category', 'label']]
    
    logging.info(f"合并后总数据条数: {len(merged_df)}")
    
    # 保存合并后的数据，使用QUOTE_ALL确保所有字段都被引号包围
    merged_df.to_csv(output_file, index=False, quoting=csv.QUOTE_ALL)
    logging.info(f"合并后的数据已保存到: {output_file}")
    
    # 统计各标签数量
    logging.info("\n各标签数据统计:")
    label_counts = merged_df['label'].value_counts()
    for label, count in label_counts.items():
        logging.info(f"{label}: {count}条")

if __name__ == "__main__":
    main() 