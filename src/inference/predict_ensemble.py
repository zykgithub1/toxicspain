import os
import sys
import pandas as pd
import torch
import numpy as np

# 添加项目根目录到系统路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.models.ensemble_model import ModelConfig, EnsembleTrainer

def main():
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
    
    # 加载测试数据
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'raw')
    test_df = pd.read_csv(os.path.join(data_dir, 'test.csv'))
    print(f"加载测试数据: {len(test_df)} 条")
    
    # 加载标签映射
    processed_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'processed')
    label_mapping = pd.read_csv(os.path.join(processed_dir, 'label_mapping.csv'))
    num_labels = len(label_mapping)
    print(f"标签数量: {num_labels}")
    
    # 初始化训练器并加载模型
    print("\n=== 使用集成模型进行预测 ===")
    trainer = EnsembleTrainer(model_configs, num_labels)
    
    # 加载ensemble模型权重，路径写死
    model_path = "/home/yikai/workspa/toxicSpan/models/ensemble/best_model.pt"
    print(f"正在加载模型：{model_path}")
    
    if os.path.exists(model_path):
        trainer.load_model(model_path)
        print("模型加载成功！")
        
        # 预处理文本
        from src.data.preprocessing import TextPreprocessor
        preprocessor = TextPreprocessor()
        test_df['cleaned_text'] = test_df['text'].apply(preprocessor.clean_text)
        
        # 生成预测
        print("\n正在生成预测...")
        predictions = trainer.predict(test_df['cleaned_text'].tolist())
        
        # 获取每个样本的最可能标签
        predicted_labels = []
        for pred in predictions:
            label_idx = np.argmax(pred)
            predicted_labels.append(label_mapping.iloc[label_idx]['label_name'])
        
        # 创建提交文件
        submission_df = pd.DataFrame({
            'id': test_df['id'],
            'label': predicted_labels
        })
        
        # 保存预测结果
        output_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'predictions')
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, 'submission_ensemble.csv')
        submission_df.to_csv(output_file, index=False)
        
        print(f"\n预测完成！结果已保存到: {output_file}")
        print(f"预测数据条数: {len(submission_df)}")
        
        # 打印标签分布
        print("\n预测标签分布:")
        label_counts = submission_df['label'].value_counts()
        for label, count in label_counts.items():
            print(f"{label:<30} {count:>8} ({count/len(submission_df)*100:.2f}%)")
    else:
        raise FileNotFoundError(f"找不到模型文件：{model_path}")

if __name__ == "__main__":
    main() 