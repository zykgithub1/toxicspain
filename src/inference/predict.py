import pandas as pd
import torch
from torch.utils.data import DataLoader
import os
import sys
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.model import ToxicSpanDataset, ModelTrainer

def predict_with_model(test_df, label_mapping, model_trainer, model_name=""):
    """
    使用模型进行预测
    
    Args:
        test_df: 测试数据DataFrame
        label_mapping: 标签映射DataFrame
        model_trainer: 模型训练器实例
        model_name: 模型名称（用于输出文件名）
    """
    # 创建测试数据集
    test_dataset = ToxicSpanDataset(
        texts=test_df['text'].values,
        labels=None,
        tokenizer=model_trainer.tokenizer
    )
    test_loader = DataLoader(test_dataset, batch_size=32)
    
    # 生成预测
    model_trainer.model.eval()
    all_preds = []
    
    print("正在生成预测...")
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(model_trainer.device)
            attention_mask = batch['attention_mask'].to(model_trainer.device)
            
            outputs = model_trainer.model(input_ids, attention_mask)
            probs = torch.sigmoid(outputs)
            # 对每个样本，选择概率最高的标签
            max_indices = torch.argmax(probs, dim=1)
            all_preds.extend(max_indices.cpu().numpy())
    
    # 将预测结果转换为标签
    predicted_labels = [label_mapping.iloc[pred]['label_name'] for pred in all_preds]
    
    # 创建提交文件
    submission_df = pd.DataFrame({
        'id': test_df['id'],
        'label': predicted_labels
    })
    
    # 保存预测结果
    output_dir = '/home/yikai/workspa/toxicSpan/data/predictions'
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f'submission_{model_name}.csv')
    submission_df.to_csv(output_file, index=False)
    
    print(f"\n预测完成！结果已保存到: {output_file}")
    print(f"预测数据条数: {len(submission_df)}")
    
    # 打印标签分布
    print("\n预测标签分布:")
    label_counts = submission_df['label'].value_counts()
    for label, count in label_counts.items():
        print(f"{label:<30} {count:>8} ({count/len(submission_df)*100:.2f}%)")
    
    return submission_df

def main():
    # 加载原始测试数据
    test_file = '/home/yikai/workspa/toxicSpan/data/raw/test.csv'
    test_df = pd.read_csv(test_file)
    print(f"加载测试数据: {len(test_df)} 条")
    
    # 加载标签映射
    label_mapping_file = '/home/yikai/workspa/toxicSpan/data/processed/label_mapping.csv'
    label_mapping = pd.read_csv(label_mapping_file)
    num_labels = len(label_mapping)
    print(f"标签数量: {num_labels}")
    
    # 初始化模型训练器并加载训练好的模型
    print("\n=== 使用训练后的模型进行预测 ===")
    model_path = '/home/yikai/workspa/toxicSpan/models/beto'
    trainer = ModelTrainer(model_path, num_labels)
    
    best_model_path = os.path.join(model_path, 'best_model.pt')
    print(f"正在加载模型：{best_model_path}")
    
    if os.path.exists(best_model_path):
        trainer.model.load_state_dict(torch.load(best_model_path))
        print("模型加载成功！")
        predict_with_model(test_df, label_mapping, trainer, "beto")
    else:
        raise FileNotFoundError(f"找不到模型文件：{best_model_path}")

if __name__ == "__main__":
    main() 