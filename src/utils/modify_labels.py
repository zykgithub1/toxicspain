import pandas as pd
import os

def modify_labels():
    # 设置文件路径
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    input_file = os.path.join(base_dir, 'data', 'predictions', 'submission_final.csv')
    output_file = os.path.join(base_dir, 'data', 'predictions', 'submission_final_modified.csv')
    
    # 读取CSV文件
    print("正在读取预测文件...")
    df = pd.read_csv(input_file)
    print(f"原始数据条数: {len(df)}")
    
    # 统计原始suicide_risk标签数量
    suicide_count_before = len(df[df['label'] == 'suicide_risk'])
    print(f"\n修改前suicide_risk标签数量: {suicide_count_before}")
    
    # 将所有suicide_risk替换为1
    df['label'] = df['label'].replace('suicide_risk', '1')
    
    # 统计修改后的标签数量
    suicide_count_after = len(df[df['label'] == '1'])
    print(f"修改后标签为1的数量: {suicide_count_after}")
    
    # 保存修改后的文件
    df.to_csv(output_file, index=False)
    print(f"\n修改完成！结果已保存到: {output_file}")

if __name__ == "__main__":
    modify_labels() 