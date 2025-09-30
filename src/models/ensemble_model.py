import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
import os
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass

@dataclass
class ModelConfig:
    model_name: str
    model_path: str
    weight: float = 1.0

class EnsembleModel(nn.Module):
    def __init__(self, model_configs: List[ModelConfig], num_labels: int):
        super().__init__()
        self.models = nn.ModuleList()
        self.tokenizers = []
        self.num_models = len(model_configs)
        
        # 写死每个模型的best_model.pt路径
        best_model_paths = [
            '/home/yikai/workspa/toxicSpan/models/beto/best_model.pt',
            '/home/yikai/workspa/toxicSpan/models/roberta-bne/best_model.pt',
            '/home/yikai/workspa/toxicSpan/models/xlm-roberta/best_model.pt',
            '/home/yikai/workspa/toxicSpan/models/mbert/best_model.pt',
        ]
        for idx, config in enumerate(model_configs):
            model = AutoModel.from_pretrained(config.model_path)
            tokenizer = AutoTokenizer.from_pretrained(config.model_path)
            classifier = nn.Sequential(
                nn.Linear(model.config.hidden_size, 768),
                nn.LayerNorm(768),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(768, 384),
                nn.LayerNorm(384),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(384, num_labels)
            )
            # 加载写死路径的best_model.pt
            best_model_path = best_model_paths[idx]
            if os.path.exists(best_model_path):
                state_dict = torch.load(best_model_path, map_location='cpu')
                backbone_prefixes = ['bert.', 'roberta.', 'xlm_roberta.', 'encoder.']
                model_state = {}
                for k, v in state_dict.items():
                    for prefix in backbone_prefixes:
                        if k.startswith(prefix):
                            model_state[k[len(prefix):]] = v
                try:
                    model.load_state_dict(model_state, strict=False)
                except Exception as e:
                    print(f"加载backbone权重时警告: {e}")
                classifier_state = {k.replace('classifier.', ''): v for k, v in state_dict.items() if k.startswith('classifier.')}
                try:
                    classifier.load_state_dict(classifier_state, strict=False)
                except Exception as e:
                    print(f"加载分类头权重时警告: {e}")
            else:
                print(f"未找到 {best_model_path}，该模型将用随机初始化参数。")
            self.models.append(nn.ModuleDict({
                'encoder': model,
                'classifier': classifier
            }))
            self.tokenizers.append(tokenizer)
        # 可学习权重参数
        self.alpha = nn.Parameter(torch.ones(self.num_models))
    
    def forward(self, input_ids_list: List[torch.Tensor], 
                attention_mask_list: List[torch.Tensor]) -> torch.Tensor:
        outputs = []
        weights = torch.softmax(self.alpha, dim=0)
        for i, model_dict in enumerate(self.models):
            encoder_output = model_dict['encoder'](
                input_ids=input_ids_list[i],
                attention_mask=attention_mask_list[i]
            )
            pooled_output = encoder_output.last_hidden_state[:, 0]
            logits = model_dict['classifier'](pooled_output)
            outputs.append(logits * weights[i])
        ensemble_output = torch.stack(outputs).sum(dim=0)
        return ensemble_output

class EnsembleTrainer:
    def __init__(self, model_configs: List[ModelConfig], num_labels: int, 
                 device: Optional[torch.device] = None):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = EnsembleModel(model_configs, num_labels).to(self.device)
        self.tokenizers = self.model.tokenizers
        
        # 使用AdamW优化器
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-5)
        # 增加CosineAnnealingLR学习率调度器
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=8, eta_min=1e-6)
        
        # 使用Focal Loss
        self.criterion = nn.BCEWithLogitsLoss()
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        self.model.train()
        self.optimizer.zero_grad()
        
        # 准备每个模型的输入
        input_ids_list = []
        attention_mask_list = []
        
        texts = batch['texts']
        if isinstance(texts, np.ndarray):
            texts = texts.tolist()
        
        for tokenizer in self.tokenizers:
            inputs = tokenizer(
                texts, 
                padding=True, 
                truncation=True, 
                max_length=256,
                return_tensors='pt'
            )
            input_ids_list.append(inputs['input_ids'].to(self.device))
            attention_mask_list.append(inputs['attention_mask'].to(self.device))
        
        labels = batch['labels'].to(self.device)
        
        outputs = self.model(input_ids_list, attention_mask_list)
        loss = self.criterion(outputs, labels)
        
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def step_scheduler(self):
        self.scheduler.step()
    
    def get_model_weights(self):
        with torch.no_grad():
            weights = torch.softmax(self.model.alpha, dim=0).cpu().numpy()
        return weights
    
    def predict(self, texts: List[str]) -> np.ndarray:
        self.model.eval()
        
        with torch.no_grad():
            # 准备每个模型的输入
            input_ids_list = []
            attention_mask_list = []
            
            if isinstance(texts, np.ndarray):
                texts = texts.tolist()
            
            for tokenizer in self.tokenizers:
                inputs = tokenizer(
                    texts, 
                    padding=True, 
                    truncation=True, 
                    max_length=256,
                    return_tensors='pt'
                )
                input_ids_list.append(inputs['input_ids'].to(self.device))
                attention_mask_list.append(inputs['attention_mask'].to(self.device))
            
            outputs = self.model(input_ids_list, attention_mask_list)
            probabilities = torch.sigmoid(outputs)
            
            return probabilities.cpu().numpy()
    
    def save_model(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)
    
    def load_model(self, path: str):
        self.model.load_state_dict(torch.load(path)) 