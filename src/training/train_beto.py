import os
import sys
import pandas as pd
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import OneCycleLR
from torch.optim import AdamW
import torch.nn as nn

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.model import ModelTrainer

def main():
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # 加载数据
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed')
    train_df = pd.read_csv(os.path.join(data_dir, 'train_final_with_aug.csv'))
    
    # 加载标签映射
    label_mapping = pd.read_csv(os.path.join(data_dir, 'label_mapping.csv'))
    num_labels = len(label_mapping)
    
    # 创建标签到索引的映射
    label_to_idx = {row['label_name']: row['label_id'] for _, row in label_mapping.iterrows()}
    
    # 将标签转换为one-hot编码
    def convert_to_one_hot(labels):
        one_hot = np.zeros((len(labels), num_labels))
        for i, label in enumerate(labels):
            if label in label_to_idx:
                one_hot[i, label_to_idx[label]] = 1
            else:
                print(f"Warning: 未知标签 '{label}' 将被忽略")
        return one_hot
    
    # 转换标签
    train_labels = convert_to_one_hot(train_df['label'].values)
    
    # 分割训练集和验证集
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_df['text'].values,
        train_labels,
        test_size=0.15,  # 增加验证集比例
        random_state=42,
        stratify=train_df['label'].values
    )
    
    print(f"\n=== 开始训练 BETO 模型 ===")
    print(f"标签数量: {num_labels}")
    print(f"标签列表: {label_mapping['label_name'].tolist()}")
    
    # 检查数据分布
    print(f"\n数据分布:")
    for label, idx in label_to_idx.items():
        train_count = np.sum(train_labels[:, idx])
        val_count = np.sum(val_labels[:, idx])
        print(f"  {label}:")
        print(f"    训练集: {train_count} ({train_count/len(train_labels)*100:.1f}%)")
        print(f"    验证集: {val_count} ({val_count/len(val_labels)*100:.1f}%)")
    
    # 初始化训练器
    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'beto')
    trainer = ModelTrainer(model_path, num_labels)
    
    # 创建数据集
    from torch.utils.data import DataLoader
    from src.models.model import ToxicSpanDataset
    
    train_dataset = ToxicSpanDataset(train_texts, train_labels, trainer.tokenizer, max_length=256)
    val_dataset = ToxicSpanDataset(val_texts, val_labels, trainer.tokenizer, max_length=256)
    
    print("\n数据集创建完成:")
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=16,  # 增加batch size
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,  # 增加batch size
        num_workers=4,
        pin_memory=True
    )
    
    # 优化器设置
    optimizer = AdamW(
        trainer.model.parameters(),
        lr=2e-5,  # 降低学习率
        weight_decay=0.01,  # 增加权重衰减
        eps=1e-8
    )
    
    # 学习率调度器
    total_steps = len(train_loader) * 15  # 15个epoch
    scheduler = OneCycleLR(
        optimizer,
        max_lr=2e-5,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy='cos'
    )
    
    # 添加梯度裁剪
    max_grad_norm = 1.0
    
    print("\n开始训练...")
    print(f"训练设备: {trainer.device}")
    print(f"Batch size: {train_loader.batch_size}")
    print(f"总批次数: {len(train_loader)}")
    print(f"学习率: {optimizer.param_groups[0]['lr']}")
    print(f"权重衰减: {optimizer.param_groups[0]['weight_decay']}")
    
    # 训练模型
    trainer.train(
        train_loader, 
        val_loader, 
        num_epochs=15,  # 增加训练轮数
        optimizer=optimizer,
        scheduler=scheduler,
        max_grad_norm=max_grad_norm
    )
    
    # 保存模型
    save_path = '/home/yikai/workspa/toxicSpan/models/beto/best_model.pt'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(trainer.model.state_dict(), save_path)
    print(f"模型已保存到: {save_path}")
    
    print("\n训练完成！最佳模型已保存。")

if __name__ == "__main__":
    main() 