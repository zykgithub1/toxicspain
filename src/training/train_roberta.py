import os
import sys
import pandas as pd
import torch
import numpy as np
from transformers import RobertaTokenizer, RobertaModel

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
    train_df = pd.read_csv(os.path.join(data_dir, 'processed_train.csv'))
    val_df = pd.read_csv(os.path.join(data_dir, 'processed_val.csv'))
    
    # 获取标签列
    label_columns = [col for col in train_df.columns if col not in ['id', 'text', 'cleaned_text', 'category', 'label', 'text_length']]
    num_labels = len(label_columns)
    
    print(f"\n=== 开始训练 RoBERTa-BNE 模型 ===")
    print(f"标签数量: {num_labels}")
    
    # 初始化tokenizer和model
    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'roberta-bne')
    tokenizer = RobertaTokenizer.from_pretrained(model_path)
    model = RobertaModel.from_pretrained(model_path)
    
    # 初始化训练器
    from src.models.model import ToxicSpanModel, ModelTrainer
    class RobertaToxicSpanModel(ToxicSpanModel):
        def __init__(self, model_path, num_labels):
            super().__init__(model_path, num_labels)
            self.bert = RobertaModel.from_pretrained(model_path)
    
    class RobertaTrainer(ModelTrainer):
        def __init__(self, model_path, num_labels):
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.tokenizer = RobertaTokenizer.from_pretrained(model_path)
            self.model = RobertaToxicSpanModel(model_path, num_labels).to(self.device)
            self.model_path = model_path
            self.optimizer = torch.optim.AdamW([
                {"params": self.model.bert.parameters(), "lr": 1e-5},
                {"params": self.model.classifier.parameters(), "lr": 2e-4}
            ], weight_decay=0.01)
            self.criterion = self.criterion = torch.nn.BCEWithLogitsLoss()
    
    trainer = RobertaTrainer(model_path, num_labels)
    
    # 准备数据
    train_texts = train_df['cleaned_text'].values
    train_labels = train_df[label_columns].values
    val_texts = val_df['cleaned_text'].values
    val_labels = val_df[label_columns].values
    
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
        batch_size=8,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        num_workers=4,
        pin_memory=True
    )
    
    print("\n开始训练...")
    print(f"训练设备: {trainer.device}")
    print(f"Batch size: {train_loader.batch_size}")
    print(f"总批次数: {len(train_loader)}")
    
    # 训练模型
    trainer.train(train_loader, val_loader, num_epochs=10)
    
    # 训练完成后，直接写死保存路径
    save_path = '/home/yikai/workspa/toxicSpan/models/roberta-bne/best_model.pt'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(trainer.model.state_dict(), save_path)
    print(f"模型已保存到: {save_path}")
    
    print("\n训练完成！最佳模型已保存。")

if __name__ == "__main__":
    main() 