import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
import os
import sys
from sklearn.model_selection import train_test_split

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.model import ToxicSpanDataset, ModelTrainer

def main():
    # 加载处理后的训练数据
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed')
    train_df = pd.read_csv(os.path.join(data_dir, 'processed_train.csv'), low_memory=False)
    
    # 获取标签列
    label_columns = [col for col in train_df.columns if col not in ['id', 'text', 'cleaned_text', 'category', 'label', 'text_length']]
    
    # 准备数据
    texts = train_df['cleaned_text'].values
    labels = train_df[label_columns].values
    
    # 划分训练集和验证集
    _, val_texts, _, val_labels = train_test_split(
        texts, labels, test_size=0.1, random_state=42
    )
    
    # 加载标签映射
    label_mapping = pd.read_csv(os.path.join(data_dir, 'label_mapping.csv'), header=None, names=['index', 'label'])
    # 跳过第一行的'0,1'标签
    label_mapping = label_mapping.iloc[1:].reset_index(drop=True)
    num_labels = len(label_mapping)
    
    # 初始化模型训练器
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'beto'))
    trainer = ModelTrainer(model_path, num_labels)
    
    # 加载训练好的模型
    best_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'best_model.pt'))
    print(f"正在加载模型：{best_model_path}")
    if os.path.exists(best_model_path):
        trainer.model.load_state_dict(torch.load(best_model_path))
        print("模型加载成功！")
    else:
        raise FileNotFoundError(f"找不到模型文件：{best_model_path}")
    
    # 创建验证数据集和数据加载器
    val_dataset = ToxicSpanDataset(val_texts, val_labels, trainer.tokenizer)
    val_loader = DataLoader(val_dataset, batch_size=16)
    
    # 在验证集上评估模型
    trainer.model.eval()
    all_preds = []
    all_labels = []
    
    print("\n开始在验证集上评估模型...")
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(trainer.device)
            attention_mask = batch['attention_mask'].to(trainer.device)
            labels = batch['labels'].to(trainer.device)
            
            outputs = trainer.model(input_ids, attention_mask)
            preds = torch.sigmoid(outputs) > 0.5
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算评估指标
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # 计算每个标签的F1分数
    label_f1_scores = {}
    for i, label in enumerate(label_columns):
        true_label = all_labels[:, i]
        pred_label = all_preds[:, i]
        
        # 计算该标签的指标
        tp = np.sum((true_label == 1) & (pred_label == 1))
        fp = np.sum((true_label == 0) & (pred_label == 1))
        fn = np.sum((true_label == 1) & (pred_label == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        label_f1_scores[label] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': np.sum(true_label == 1)
        }
    
    # 计算整体指标
    exact_match = np.mean(np.all(all_preds == all_labels, axis=1))
    macro_f1 = np.mean([scores['f1'] for scores in label_f1_scores.values()])
    
    # 打印评估结果
    print("\n=== 验证集评估结果 ===")
    print(f"完全匹配准确率: {exact_match:.4f}")
    print(f"宏平均F1分数: {macro_f1:.4f}")
    
    print("\n各标签的F1分数:")
    metrics_df = pd.DataFrame.from_dict(label_f1_scores, orient='index')
    metrics_df = metrics_df.sort_values('f1', ascending=False)
    print(metrics_df.round(4))
    
    # 保存评估结果
    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'evaluation')
    os.makedirs(output_dir, exist_ok=True)
    metrics_df.to_csv(os.path.join(output_dir, 'validation_metrics.csv'))
    print(f"\n详细评估结果已保存到 validation_metrics.csv")

if __name__ == "__main__":
    main() 