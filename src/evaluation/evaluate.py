import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from collections import defaultdict

def convert_labels_to_set(labels):
    """将逗号分隔的标签字符串转换为集合"""
    if pd.isna(labels):
        return set()
    return set(labels.split(','))

def evaluate_predictions(predictions_df, ground_truth_df, model_name=""):
    # 确保数据按ID排序
    predictions_df = predictions_df.sort_values('id')
    ground_truth_df = ground_truth_df.sort_values('id')
    
    # 将标签转换为集合
    pred_labels = [convert_labels_to_set(labels) for labels in predictions_df['label']]
    true_labels = [convert_labels_to_set(labels) for labels in ground_truth_df['label']]
    
    # 计算每个样本的准确率
    exact_matches = sum(1 for p, t in zip(pred_labels, true_labels) if p == t)
    accuracy = exact_matches / len(pred_labels)
    
    # 计算每个标签的统计信息
    label_stats = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})
    all_labels = set()
    
    for pred, true in zip(pred_labels, true_labels):
        all_labels.update(pred)
        all_labels.update(true)
        
        for label in pred & true:  # 真阳性
            label_stats[label]['tp'] += 1
        for label in pred - true:  # 假阳性
            label_stats[label]['fp'] += 1
        for label in true - pred:  # 假阴性
            label_stats[label]['fn'] += 1
    
    # 计算每个标签的指标
    label_metrics = {}
    for label in all_labels:
        stats = label_stats[label]
        tp = stats['tp']
        fp = stats['fp']
        fn = stats['fn']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        label_metrics[label] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': tp + fn
        }
    
    # 计算宏平均和微平均指标
    macro_precision = np.mean([metrics['precision'] for metrics in label_metrics.values()])
    macro_recall = np.mean([metrics['recall'] for metrics in label_metrics.values()])
    macro_f1 = np.mean([metrics['f1'] for metrics in label_metrics.values()])
    
    total_tp = sum(stats['tp'] for stats in label_stats.values())
    total_fp = sum(stats['fp'] for stats in label_stats.values())
    total_fn = sum(stats['fn'] for stats in label_stats.values())
    
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    micro_f1 = 2 * (micro_precision * micro_recall) / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0
    
    # 打印总体指标
    print(f"\n=== {model_name} 评估指标 ===")
    print(f"准确率（完全匹配）: {accuracy:.4f}")
    print(f"\n宏平均指标:")
    print(f"Precision: {macro_precision:.4f}")
    print(f"Recall: {macro_recall:.4f}")
    print(f"F1: {macro_f1:.4f}")
    
    print(f"\n微平均指标:")
    print(f"Precision: {micro_precision:.4f}")
    print(f"Recall: {micro_recall:.4f}")
    print(f"F1: {micro_f1:.4f}")
    
    # 打印每个标签的指标
    print(f"\n=== {model_name} 各标签评估指标 ===")
    metrics_df = pd.DataFrame.from_dict(label_metrics, orient='index')
    metrics_df = metrics_df.sort_values('f1', ascending=False)
    print(metrics_df.round(4))
    
    # 保存详细指标到CSV文件
    metrics_df.to_csv(f'data/predictions/label_metrics_{model_name}.csv')
    print(f"\n详细指标已保存到 data/predictions/label_metrics_{model_name}.csv")
    
    return {
        'accuracy': accuracy,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'micro_precision': micro_precision,
        'micro_recall': micro_recall,
        'micro_f1': micro_f1,
        'label_metrics': label_metrics
    }

def main():
    # 加载真实标签
    ground_truth_df = pd.read_csv('data/raw/sample_submission.csv')
    
    # 评估原始BETO模型
    base_predictions = pd.read_csv('data/predictions/submission_base.csv')
    base_metrics = evaluate_predictions(base_predictions, ground_truth_df, "原始BETO模型")
    
    # 评估训练后的模型
    trained_predictions = pd.read_csv('data/predictions/submission_trained.csv')
    trained_metrics = evaluate_predictions(trained_predictions, ground_truth_df, "训练后的模型")
    
    # 打印模型对比
    print("\n=== 模型性能对比 ===")
    comparison_df = pd.DataFrame({
        '指标': ['准确率', '宏平均F1', '微平均F1'],
        '原始BETO模型': [
            f"{base_metrics['accuracy']:.4f}",
            f"{base_metrics['macro_f1']:.4f}",
            f"{base_metrics['micro_f1']:.4f}"
        ],
        '训练后的模型': [
            f"{trained_metrics['accuracy']:.4f}",
            f"{trained_metrics['macro_f1']:.4f}",
            f"{trained_metrics['micro_f1']:.4f}"
        ]
    })
    print(comparison_df.to_string(index=False))

if __name__ == "__main__":
    main() 