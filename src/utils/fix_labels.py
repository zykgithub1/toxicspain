import pandas as pd
import os

def fix_suicide_risk_labels(file_path):
    """
    将CSV文件中所有的'suicide_risk'标签替换为'1'
    
    Args:
        file_path: CSV文件的路径
    """
    print(f"正在处理文件: {file_path}")
    
    # 读取CSV文件
    df = pd.read_csv(file_path)
    
    # 统计原始的suicide_risk数量
    original_count = len(df[df['label'] == 'suicide_risk'])
    print(f"找到 {original_count} 个 'suicide_risk' 标签")
    
    # 替换标签
    df['label'] = df['label'].replace('suicide_risk', '1')
    
    # 保存修改后的文件
    df.to_csv(file_path, index=False)
    print(f"文件已更新，所有 'suicide_risk' 标签已替换为 '1'")
    
    # 验证
    df_check = pd.read_csv(file_path)
    remaining = len(df_check[df_check['label'] == 'suicide_risk'])
    print(f"验证: 剩余 'suicide_risk' 标签数量: {remaining}")

if __name__ == "__main__":
    # 获取submission_final.csv的路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    submission_path = os.path.join(current_dir, '..', '..', 'data', 'predictions', 'submission_final.csv')
    
    # 执行修复
    fix_suicide_risk_labels(submission_path) 