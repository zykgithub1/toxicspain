import os
import sys
import pandas as pd
import torch
import numpy as np
from transformers import XLMRobertaTokenizer, XLMRobertaModel
from torch import nn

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
    
    print(f"\n=== 开始训练 XLM-RoBERTa 模型 ===")
    print(f"标签数量: {num_labels}")
    
    # 初始化tokenizer和model
    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'xlm-roberta')
    tokenizer = XLMRobertaTokenizer.from_pretrained(model_path)
    model = XLMRobertaModel.from_pretrained(model_path)
    
    # 初始化训练器
    from src.models.model import ToxicSpanModel, ModelTrainer
    class XLMRobertaToxicSpanModel(nn.Module):
        def __init__(self, model_path, num_labels):
            super().__init__()
            self.bert = XLMRobertaModel.from_pretrained(model_path)
            self.dropout1 = nn.Dropout(0.3)
            self.dropout2 = nn.Dropout(0.2)
            self.classifier = nn.Sequential(
                nn.Linear(self.bert.config.hidden_size, 768),
                nn.LayerNorm(768),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(768, 384),
                nn.LayerNorm(384),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(384, num_labels)
            )
            # 分类头权重初始化
            for m in self.classifier.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        m.bias.data.fill_(0.0)

        def forward(self, input_ids, attention_mask):
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            pooled_output = outputs.pooler_output
            pooled_output = self.dropout1(pooled_output)
            logits = self.classifier(pooled_output)
            return logits
    
    class XLMRobertaTrainer(ModelTrainer):
        def __init__(self, model_path, num_labels):
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.tokenizer = XLMRobertaTokenizer.from_pretrained(model_path)
            self.model = XLMRobertaToxicSpanModel(model_path, num_labels).to(self.device)
            self.model_path = model_path
            self.optimizer = torch.optim.AdamW([
                {"params": self.model.bert.parameters(), "lr": 1e-5},
                {"params": self.model.classifier.parameters(), "lr": 2e-4}
            ], weight_decay=0.01)
            self.criterion = self.criterion = torch.nn.BCEWithLogitsLoss()
    
    trainer = XLMRobertaTrainer(model_path, num_labels)
    
    # 准备数据
    train_texts = train_df['cleaned_text'].values
    train_labels = train_df[label_columns].values
    val_texts = val_df['cleaned_text'].values
    val_labels = val_df[label_columns].values
    
    # 调试：打印val_labels分布
    print("val_labels shape:", val_labels.shape)
    print("val_labels unique:", np.unique(val_labels))
    print("val_labels sum per label:", np.sum(val_labels, axis=0))
    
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
    # 在evaluate方法里加调试
    old_evaluate = trainer.model.eval
    def debug_eval(*args, **kwargs):
        result = old_evaluate(*args, **kwargs)
        # 只在验证时打印一批sigmoid输出分布
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                input_ids = batch['input_ids'].to(trainer.device)
                attention_mask = batch['attention_mask'].to(trainer.device)
                outputs = trainer.model(input_ids, attention_mask)
                sig = torch.sigmoid(outputs)
                print(f"sigmoid(outputs) mean: {sig.mean().item():.4f}, min: {sig.min().item():.4f}, max: {sig.max().item():.4f}")
                if i > 2:
                    break
        return result
    trainer.model.eval = debug_eval
    trainer.train(train_loader, val_loader, num_epochs=10)
    
    # 训练完成后，直接写死保存路径
    save_path = '/home/yikai/workspa/toxicSpan/models/xlm-roberta/best_model.pt'
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(trainer.model.state_dict(), save_path)
    print(f"模型已保存到: {save_path}")
    
    print("\n训练完成！最佳模型已保存。")

if __name__ == "__main__":
    main() 