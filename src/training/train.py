import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import torch
import os
import sys
from tqdm import tqdm

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.model import ToxicSpanDataset, ModelTrainer

def main():
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # 加载处理后的数据
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed')
    train_df = pd.read_csv(os.path.join(data_dir, 'processed_train.csv'), low_memory=False)
    val_df = pd.read_csv(os.path.join(data_dir, 'processed_val.csv'), low_memory=False)
    
    print(f"加载数据完成:")
    print(f"训练集: {len(train_df)} 条")
    print(f"验证集: {len(val_df)} 条")
    
    # 获取标签列
    label_columns = [col for col in train_df.columns if col not in ['id', 'text', 'cleaned_text', 'category', 'label', 'text_length']]
    print(f"标签数量: {len(label_columns)}")
    
    # 准备数据
    train_texts = train_df['cleaned_text'].values
    train_labels = train_df[label_columns].values
    val_texts = val_df['cleaned_text'].values
    val_labels = val_df[label_columns].values
    
    # 初始化模型训练器
    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'beto')
    print(f"\n使用模型路径: {model_path}")
    trainer = ModelTrainer(model_path, len(label_columns))
    
    # 创建数据集
    train_dataset = ToxicSpanDataset(train_texts, train_labels, trainer.tokenizer, max_length=256)
    val_dataset = ToxicSpanDataset(val_texts, val_labels, trainer.tokenizer, max_length=256)
    
    print("\n数据集创建完成:")
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,  # 减小batch size以增加随机性
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=16,  # 验证时可以用更大的batch size
        num_workers=4,
        pin_memory=True
    )
    
    print("\n开始训练...")
    print(f"训练设备: {trainer.device}")
    print(f"Batch size: {train_loader.batch_size}")
    print(f"总批次数: {len(train_loader)}")
    
    # 训练模型
    trainer.train(train_loader, val_loader, num_epochs=10)  # 增加训练轮数
    
    print("\n训练完成！最佳模型已保存。")

if __name__ == "__main__":
    main() 