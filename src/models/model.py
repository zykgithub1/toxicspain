import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer, BertModel, BertTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, accuracy_score
import numpy as np
import os
from tqdm import tqdm

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * bce_loss
        return focal_loss.mean()

class ToxicSpanDataset(Dataset):
    def __init__(self, texts, labels=None, tokenizer=None, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }
        
        if self.labels is not None:
            item['labels'] = torch.FloatTensor(self.labels[idx])
            
        return item

class ToxicSpanModel(nn.Module):
    def __init__(self, model_name, num_labels, dropout_rate=0.3):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # 使用两层线性层，中间加入LayerNorm
        self.layer_norm = nn.LayerNorm(self.bert.config.hidden_size)
        self.classifier1 = nn.Linear(self.bert.config.hidden_size, 512)
        self.classifier2 = nn.Linear(512, num_labels)
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """初始化分类器权重"""
        nn.init.xavier_uniform_(self.classifier1.weight)
        nn.init.xavier_uniform_(self.classifier2.weight)
        nn.init.zeros_(self.classifier1.bias)
        nn.init.zeros_(self.classifier2.bias)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # 使用[CLS]标记的输出
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        # 应用dropout和layer normalization
        x = self.dropout1(pooled_output)
        x = self.layer_norm(x)
        
        # 通过分类器
        x = torch.relu(self.classifier1(x))
        x = self.dropout2(x)
        x = self.classifier2(x)
        
        return x

class ModelTrainer:
    def __init__(self, model_name, num_labels, device=None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = ToxicSpanModel(model_name, num_labels).to(self.device)
        self.model_path = model_name
        self.criterion = nn.BCEWithLogitsLoss()
        
    def calculate_class_weights(self, labels):
        pos_counts = labels.sum(dim=0)
        neg_counts = len(labels) - pos_counts
        pos_weights = neg_counts / pos_counts
        return pos_weights.to(self.device)
        
    def train(self, train_loader, val_loader, num_epochs, optimizer, scheduler, max_grad_norm):
        best_val_loss = float('inf')
        patience = 3
        patience_counter = 0
        
        for epoch in range(num_epochs):
            # 训练阶段
            self.model.train()
            total_train_loss = 0
            train_steps = 0
            
            # 创建训练进度条
            train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
            
            for batch in train_pbar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(input_ids, attention_mask)
                loss = self.criterion(outputs, labels)
                
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                
                optimizer.step()
                scheduler.step()
                
                total_train_loss += loss.item()
                train_steps += 1
                
                # 更新进度条
                train_pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{total_train_loss/train_steps:.4f}',
                    'lr': f'{scheduler.get_last_lr()[0]:.2e}'
                })
            
            avg_train_loss = total_train_loss / len(train_loader)
            
            # 验证阶段
            self.model.eval()
            total_val_loss = 0
            val_steps = 0
            val_predictions = []
            val_labels = []
            
            # 创建验证进度条
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            
            with torch.no_grad():
                for batch in val_pbar:
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    
                    outputs = self.model(input_ids, attention_mask)
                    loss = self.criterion(outputs, labels)
                    
                    total_val_loss += loss.item()
                    val_steps += 1
                    
                    val_predictions.extend(torch.sigmoid(outputs).cpu().numpy())
                    val_labels.extend(labels.cpu().numpy())
                    
                    # 更新进度条
                    val_pbar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'avg_loss': f'{total_val_loss/val_steps:.4f}'
                    })
            
            avg_val_loss = total_val_loss / len(val_loader)
            
            # 计算验证集的F1分数
            val_predictions = np.array(val_predictions)
            val_labels = np.array(val_labels)
            val_f1 = f1_score(val_labels, val_predictions > 0.5, average='weighted')
            
            print(f'\nEpoch {epoch+1}/{num_epochs} Summary:')
            print(f'Average Training Loss: {avg_train_loss:.4f}')
            print(f'Average Validation Loss: {avg_val_loss:.4f}')
            print(f'Validation F1 Score: {val_f1:.4f}')
            print(f'Learning Rate: {scheduler.get_last_lr()[0]:.2e}')
            
            # 早停检查
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # 保存最佳模型
                save_path = os.path.join(self.model_path, 'best_model.pt')
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(self.model.state_dict(), save_path)
                print(f'New best model saved! Validation Loss: {avg_val_loss:.4f}')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f'Early stopping triggered after {epoch+1} epochs')
                    break
                print(f'No improvement for {patience_counter} epochs')
    
    def evaluate(self, val_loader):
        self.model.eval()
        all_preds = []
        all_labels = []
        total_batches = len(val_loader)
        update_interval = max(1, total_batches // 20)  # 5%的间隔
        
        print("\nValidating...", flush=True)
        
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                preds = torch.sigmoid(outputs) > 0.5
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                # 每5%更新一次进度
                if (i + 1) % update_interval == 0:
                    progress = (i + 1) / total_batches * 100
                    print(f"Validation Progress: {progress:.1f}%", flush=True)
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        f1 = f1_score(all_labels, all_preds, average='weighted')
        acc = accuracy_score(all_labels, all_preds)
        
        return f1, acc
    
    def save_model(self, path):
        # 确保模型保存在对应的子目录中
        if not os.path.isabs(self.model_path):
            # 如果是相对路径，构建完整路径
            full_model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', self.model_path)
        else:
            full_model_path = self.model_path
            
        # 确保保存目录存在
        os.makedirs(full_model_path, exist_ok=True)
        
        # 在对应子目录中保存模型
        save_path = os.path.join(full_model_path, path)
        torch.save(self.model.state_dict(), save_path)
        print(f"模型已保存到: {save_path}")
    
    def load_model(self, path):
        model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', path)
        self.model.load_state_dict(torch.load(model_path)) 