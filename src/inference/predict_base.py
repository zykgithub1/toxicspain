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

def predict_with_base_model(test_df, label_mapping, model_trainer, model_name="base"):
    """
    使用原始BETO模型进行预测
    
    Args:
        test_df: 测试数据DataFrame
        label_mapping: 标签映射DataFrame
        model_trainer: 模型训练器实例
        model_name: 模型名称（用于输出文件名）
    """
    # 首先对测试数据进行预处理
    from src.data.preprocessing import TextPreprocessor
    preprocessor = TextPreprocessor()
    
    # 清理文本
    test_df['cleaned_text'] = test_df['text'].apply(preprocessor.clean_text)
    
    # 创建测试数据集
    test_dataset = ToxicSpanDataset(test_df['cleaned_text'].values, None, model_trainer.tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=32)
    
    # 生成预测
    model_trainer.model.eval()
    all_preds = []
    
    print("正在使用原始BETO模型生成预测...")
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
        'id': range(45806, 45806 + len(test_df)),  # 从45806开始的ID
        'label': predicted_labels
    })
    
    # 保存预测结果
    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'predictions')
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
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'raw')
    test_df = pd.read_csv(os.path.join(data_dir, 'test.csv'))
    print(f"加载测试数据: {len(test_df)} 条")
    
    # 加载标签映射
    processed_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed')
    label_mapping = pd.read_csv(os.path.join(processed_dir, 'label_mapping.csv'))
    num_labels = len(label_mapping)
    print(f"标签数量: {num_labels}")
    
    # 初始化模型训练器（使用原始BETO模型）
    print("\n=== 使用原始BETO模型进行预测 ===")
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'beto'))
    trainer = ModelTrainer(model_path, num_labels)
    print("已加载原始BETO模型")
    
    # 使用原始模型进行预测
    predict_with_base_model(test_df, label_mapping, trainer)

if __name__ == "__main__":
    main() 