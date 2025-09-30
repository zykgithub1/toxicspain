import pandas as pd
import os

def update_labels(input_file, output_file):
    """
    更新训练集中的标签，将标签'1'替换为'suicide_risk'
    
    Args:
        input_file (str): 输入文件路径
        output_file (str): 输出文件路径
    """
    print(f"正在读取文件: {input_file}")
    
    # 读取CSV文件
    df = pd.read_csv(input_file)
    
    # 统计原始的标签'1'数量
    original_count = df[df['label'].str.contains('1', na=False)].shape[0]
    print(f"找到 {original_count} 条包含标签'1'的记录")
    
    # 更新标签
    # 使用正则表达式确保只替换完整的标签'1'，而不是标签中包含1的其他标签
    df['label'] = df['label'].str.replace(r'(^|,)1($|,)', r'\1suicide_risk\2', regex=True)
    
    # 统计更新后的suicide_risk标签数量
    updated_count = df[df['label'].str.contains('suicide_risk', na=False)].shape[0]
    print(f"更新后包含'suicide_risk'标签的记录数: {updated_count}")
    
    # 保存更新后的文件
    df.to_csv(output_file, index=False)
    print(f"已将更新后的数据保存到: {output_file}")
    
    # 验证更新
    if original_count == updated_count:
        print("✓ 标签更新成功完成")
    else:
        print("! 警告：更新前后的记录数不匹配，请检查数据")

def main():
    # 设置文件路径
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    input_file = os.path.join(base_dir, 'data', 'raw', 'train.csv')
    output_file = os.path.join(base_dir, 'data', 'raw', 'train_updated.csv')
    
    # 执行更新
    update_labels(input_file, output_file)
    
    # 如果更新成功，备份原文件并重命名新文件
    if os.path.exists(output_file):
        backup_file = input_file + '.backup'
        os.rename(input_file, backup_file)
        os.rename(output_file, input_file)
        print(f"\n原文件已备份为: {backup_file}")
        print(f"新文件已重命名为: {input_file}")

if __name__ == "__main__":
    main() 