import pandas as pd
import os

def check_data_distribution():
    """
    检查各个数据文件中的标签分布
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    
    # 检查所有相关文件
    files = {
        'train_final.csv': os.path.join(base_dir, 'data', 'processed', 'train_final.csv'),
        'augmented_only.csv': os.path.join(base_dir, 'data', 'augmented', 'augmented_only.csv'),
        'processed_train.csv': os.path.join(base_dir, 'data', 'processed', 'processed_train.csv'),
        'original_train.csv': os.path.join(base_dir, 'data', 'raw', 'train.csv')
    }
    
    for name, file_path in files.items():
        if os.path.exists(file_path):
            print(f"\n检查文件: {name}")
            print('='*80)
            
            df = pd.read_csv(file_path)
            print(f"总数据量: {len(df)} 条")
            
            # 检查标签分布
            if 'label' in df.columns:
                label_counts = df['label'].value_counts()
                print("\n标签分布:")
                for label, count in label_counts.items():
                    print(f"{label:<30} {count:>8} ({count/len(df)*100:.2f}%)")
            
            # 如果是处理后的文件，可能有独立的标签列
            label_columns = [col for col in df.columns if col not in ['id', 'text', 'cleaned_text', 'category', 'label', 'text_length']]
            if label_columns:
                print("\n独立标签列统计:")
                for label in label_columns:
                    if df[label].dtype in ['int64', 'float64']:
                        count = df[label].sum()
                        print(f"{label:<30} {count:>8}")

if __name__ == "__main__":
    check_data_distribution() 