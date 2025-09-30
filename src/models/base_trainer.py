import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Optional, Tuple
import os
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from datetime import datetime

class TextClassificationDataset(Dataset):
    def __init__(self, texts: List[str], labels: torch.Tensor, tokenizer, max_length: int = 256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        inputs = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': inputs['input_ids'].squeeze(0),
            'attention_mask': inputs['attention_mask'].squeeze(0),
            'labels': self.labels[idx]
        }

class BaseTrainer:
    def __init__(
        self,
        model_name: str,
        model_path: str,
        num_labels: int,
        learning_rate: float = 2e-5,
        batch_size: int = 16,
        max_length: int = 256,
        device: Optional[torch.device] = None
    ):
        self.model_name = model_name
        self.model_path = model_path
        self.num_labels = num_labels
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 初始化模型和tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = self._create_model()
        self.model.to(self.device)
        
        # 损失函数
        self.criterion = nn.BCEWithLogitsLoss()
    
    def _create_model(self):
        base_model = AutoModel.from_pretrained(self.model_path)
        
        class ClassificationModel(nn.Module):
            def __init__(self, base_model, num_labels):
                super().__init__()
                self.base_model = base_model
                self.dropout = nn.Dropout(0.1)
                self.classifier = nn.Linear(base_model.config.hidden_size, num_labels)
            
            def forward(self, input_ids, attention_mask):
                outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask)
                pooled_output = outputs.last_hidden_state[:, 0]
                pooled_output = self.dropout(pooled_output)
                logits = self.classifier(pooled_output)
                return logits
        
        return ClassificationModel(base_model, self.num_labels)
    
    def _compute_metrics(self, predictions: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
        """计算各项评估指标"""
        # 将预测概率转换为二值标签
        pred_labels = (predictions >= threshold).astype(int)
        
        # 计算每个标签的指标
        metrics = {
            'accuracy': accuracy_score(labels.flatten(), pred_labels.flatten()),
            'precision_micro': precision_score(labels, pred_labels, average='micro'),
            'recall_micro': recall_score(labels, pred_labels, average='micro'),
            'f1_micro': f1_score(labels, pred_labels, average='micro'),
            'precision_macro': precision_score(labels, pred_labels, average='macro'),
            'recall_macro': recall_score(labels, pred_labels, average='macro'),
            'f1_macro': f1_score(labels, pred_labels, average='macro')
        }
        
        return metrics
    
    def evaluate(self, dataloader: DataLoader) -> Tuple[float, Dict[str, float]]:
        """评估模型性能"""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        total_batches = len(dataloader)
        update_interval = max(1, total_batches // 20)  # 5%的间隔
        
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                loss = self.criterion(outputs, labels)
                predictions = torch.sigmoid(outputs)
                
                total_loss += loss.item()
                all_predictions.append(predictions.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
                
                # 每5%更新一次进度
                if (i + 1) % update_interval == 0:
                    progress = (i + 1) / total_batches * 100
                    print(f'Validation Progress: {progress:.1f}%', flush=True)
        
        avg_loss = total_loss / len(dataloader)
        all_predictions = np.vstack(all_predictions)
        all_labels = np.vstack(all_labels)
        
        metrics = self._compute_metrics(all_predictions, all_labels)
        return avg_loss, metrics
    
    def train(
        self,
        train_texts: List[str],
        train_labels: torch.Tensor,
        val_texts: List[str],
        val_labels: torch.Tensor,
        num_epochs: int = 5,
        patience: int = 3,
        warmup_steps: int = 0
    ):
        # 创建数据集和数据加载器
        train_dataset = TextClassificationDataset(
            train_texts, train_labels, self.tokenizer, self.max_length
        )
        val_dataset = TextClassificationDataset(
            val_texts, val_labels, self.tokenizer, self.max_length
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size * 2,
            num_workers=4
        )
        
        # 优化器
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        
        # 学习率调度器
        total_steps = len(train_loader) * num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # 训练循环
        best_val_loss = float('inf')
        no_improve = 0
        
        for epoch in range(num_epochs):
            # 训练阶段
            self.model.train()
            total_loss = 0
            batch_count = 0
            total_batches = len(train_loader)
            update_interval = max(1, total_batches // 20)  # 5%的间隔
            
            print(f'\nEpoch {epoch+1}/{num_epochs}', flush=True)
            print('Training...', flush=True)
            
            for i, batch in enumerate(train_loader):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(input_ids, attention_mask)
                loss = self.criterion(outputs, labels)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
                batch_count += 1
                
                # 每5%更新一次进度
                if (i + 1) % update_interval == 0:
                    progress = (i + 1) / total_batches * 100
                    avg_loss = total_loss / batch_count
                    print(f'Progress: {progress:.1f}% | Loss: {avg_loss:.4f}', flush=True)
            
            avg_train_loss = total_loss / total_batches
            
            # 验证阶段
            print('\nValidating...', flush=True)
            avg_val_loss, val_metrics = self.evaluate(val_loader)
            
            print(f'\nEpoch {epoch+1} Results:', flush=True)
            print(f'Average Train Loss: {avg_train_loss:.4f}', flush=True)
            print(f'Average Val Loss: {avg_val_loss:.4f}', flush=True)
            print('\nValidation Metrics:', flush=True)
            print(f'Accuracy: {val_metrics["accuracy"]:.4f}', flush=True)
            print(f'Micro Precision: {val_metrics["precision_micro"]:.4f}', flush=True)
            print(f'Micro Recall: {val_metrics["recall_micro"]:.4f}', flush=True)
            print(f'Micro F1: {val_metrics["f1_micro"]:.4f}', flush=True)
            print(f'Macro Precision: {val_metrics["precision_macro"]:.4f}', flush=True)
            print(f'Macro Recall: {val_metrics["recall_macro"]:.4f}', flush=True)
            print(f'Macro F1: {val_metrics["f1_macro"]:.4f}', flush=True)
            
            # 保存最佳模型
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                self.save_model('best_model.pt')
                print(f'New best model saved! Val Loss: {avg_val_loss:.4f}', flush=True)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f'\nEarly stopping after {epoch+1} epochs', flush=True)
                    break
    
    def predict(self, texts: List[str]) -> np.ndarray:
        self.model.eval()
        dataset = TextClassificationDataset(
            texts, 
            torch.zeros((len(texts), self.num_labels)), 
            self.tokenizer, 
            self.max_length
        )
        dataloader = DataLoader(dataset, batch_size=self.batch_size * 2)
        
        all_predictions = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc='Predicting'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                predictions = torch.sigmoid(outputs)
                all_predictions.append(predictions.cpu().numpy())
        
        return np.vstack(all_predictions)
    
    def save_model(self, filename: str):
        # 获取模型特定的保存目录
        model_dir = os.path.dirname(self.model_path)
        
        # 确保模型名称存在
        if not hasattr(self, 'model_name'):
            raise ValueError("模型名称未设置，请确保在初始化时设置model_name")
            
        # 创建模型特定的文件名
        model_specific_filename = f"{self.model_name}_{filename}"
        save_path = os.path.join(model_dir, model_specific_filename)
        
        # 打印保存信息并确认
        print(f"\n准备保存模型:")
        print(f"- 模型名称: {self.model_name}")
        print(f"- 保存路径: {save_path}")
        
        # 检查目录是否存在，不存在则创建
        os.makedirs(model_dir, exist_ok=True)
        
        # 如果文件已存在，添加时间戳避免覆盖
        if os.path.exists(save_path):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base, ext = os.path.splitext(save_path)
            save_path = f"{base}_{timestamp}{ext}"
            print(f"- 文件已存在，使用新路径: {save_path}")
        
        # 保存模型
        torch.save(self.model.state_dict(), save_path)
        print(f"模型已成功保存到: {save_path}\n")
    
    def load_model(self, filename: str):
        load_path = os.path.join(os.path.dirname(self.model_path), filename)
        self.model.load_state_dict(torch.load(load_path))
        print(f'Model loaded from {load_path}') 