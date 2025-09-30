import os
import sys
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import numpy as np

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.ensemble_model import ModelConfig, EnsembleTrainer
from src.models.model import ToxicSpanDataset

def main():
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True
    
    # 设置模型配置
    model_configs = [
        ModelConfig(
            model_name="BETO",
            model_path="/home/yikai/workspa/toxicSpan/models/beto",
            weight=1.0
        ),
        ModelConfig(
            model_name="RoBERTa-BNE",
            model_path="/home/yikai/workspa/toxicSpan/models/roberta-bne",
            weight=1.0
        ),
        ModelConfig(
            model_name="XLM-RoBERTa",
            model_path="/home/yikai/workspa/toxicSpan/models/xlm-roberta",
            weight=1.0
        ),
        ModelConfig(
            model_name="mBERT",
            model_path="/home/yikai/workspa/toxicSpan/models/mbert",
            weight=1.0
        )
    ]
    
    # 加载数据
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed')
    train_df = pd.read_csv(os.path.join(data_dir, 'processed_train.csv'))
    val_df = pd.read_csv(os.path.join(data_dir, 'processed_val.csv'))
    
    # 获取标签列
    label_columns = [col for col in train_df.columns if col not in ['id', 'text', 'cleaned_text', 'category', 'label', 'text_length']]
    num_labels = len(label_columns)
    
    print(f"\n=== 开始集成学习训练 ===")
    print(f"使用模型数量: {len(model_configs)}")
    for config in model_configs:
        print(f"- {config.model_name} (权重: {config.weight})")
    print(f"标签数量: {num_labels}")
    
    # 初始化训练器
    trainer = EnsembleTrainer(model_configs, num_labels)
    
    # 准备数据
    train_texts = train_df['cleaned_text'].values
    train_labels = torch.FloatTensor(train_df[label_columns].values)
    val_texts = val_df['cleaned_text'].values
    val_labels = torch.FloatTensor(val_df[label_columns].values)
    
    # 创建数据加载器
    train_batch_size = 4  # 减小批次大小以适应多个模型
    val_batch_size = 8
    
    train_dataset = {
        'texts': train_texts,
        'labels': train_labels
    }
    
    val_dataset = {
        'texts': val_texts,
        'labels': val_labels
    }
    
    # 训练循环
    num_epochs = 8
    best_val_loss = float('inf')
    patience = 3
    no_improve = 0
    
    # 创建ensemble模型保存目录
    ensemble_model_dir = '/home/yikai/workspa/toxicSpan/models/ensemble'
    os.makedirs(ensemble_model_dir, exist_ok=True)
    
    print("\n开始训练...")
    total_steps = len(train_texts) // train_batch_size + int(len(train_texts) % train_batch_size != 0)
    update_interval = max(1, total_steps // 20)  # 每5%打印一次
    for epoch in range(num_epochs):
        # 训练阶段
        total_loss = 0
        steps = 0
        
        for i in range(0, len(train_texts), train_batch_size):
            batch = {
                'texts': train_texts[i:i+train_batch_size],
                'labels': train_labels[i:i+train_batch_size]
            }
            loss = trainer.train_step(batch)
            total_loss += loss
            steps += 1
            
            # 每5%打印一次进度
            if steps % update_interval == 0 or steps == total_steps:
                progress = steps / total_steps * 100
                avg_loss = total_loss / steps
                print(f"Progress: {progress:.1f}% | Loss: {avg_loss:.4f}", flush=True)
        
        avg_train_loss = total_loss / steps
        
        # 验证阶段
        val_loss = 0
        val_steps = 0
        all_preds = []
        all_labels = []
        
        print("val_labels unique:", np.unique(val_labels))
        print("val_labels sum per label:", torch.sum(val_labels, dim=0))
        
        for i in range(0, len(val_texts), val_batch_size):
            batch = {
                'texts': val_texts[i:i+val_batch_size],
                'labels': val_labels[i:i+val_batch_size]
            }
            with torch.no_grad():
                texts = batch['texts']
                if isinstance(texts, np.ndarray):
                    texts = texts.tolist()
                outputs = trainer.model(
                    [tokenizer(
                        texts,
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors='pt'
                    )['input_ids'].to(trainer.device) for tokenizer in trainer.tokenizers],
                    [tokenizer(
                        texts,
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors='pt'
                    )['attention_mask'].to(trainer.device) for tokenizer in trainer.tokenizers]
                )
                loss = trainer.criterion(outputs, batch['labels'].to(trainer.device))
                val_loss += loss.item()
                val_steps += 1

                # 统计指标
                preds = (torch.sigmoid(outputs) > 0.5).cpu().numpy()
                labels = batch['labels'].cpu().numpy()
                all_preds.append(preds)
                all_labels.append(labels)
        
        avg_val_loss = val_loss / val_steps
        
        # 合并所有预测和标签
        all_preds = np.concatenate(all_preds, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        
        from sklearn.metrics import f1_score, accuracy_score
        f1 = f1_score(all_labels, all_preds, average='weighted')
        acc = accuracy_score(all_labels, all_preds)
        
        print(f"\nEpoch {epoch+1} 结果:")
        print(f"平均训练损失: {avg_train_loss:.4f}")
        print(f"平均验证损失: {avg_val_loss:.4f}")
        print(f"验证 F1: {f1:.4f}")
        print(f"验证 Accuracy: {acc:.4f}")
        print(f"当前学习率: {trainer.optimizer.param_groups[0]['lr']:.2e}")
        # 打印当前各模型权重
        weights = trainer.get_model_weights()
        for idx, config in enumerate(model_configs):
            print(f"模型 {config.model_name} 当前权重: {weights[idx]:.4f}")
        # 每个epoch后调用学习率调度器
        trainer.step_scheduler()
        
        # 保存最佳模型到独立目录
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model_save_path = os.path.join(ensemble_model_dir, 'best_model.pt')
            trainer.save_model(model_save_path)
            print(f"保存新的最佳模型到: {model_save_path}")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"\n验证损失在{patience}个epoch内没有改善，停止训练。")
                break
    
    print("\n训练完成！")

if __name__ == "__main__":
    main() 