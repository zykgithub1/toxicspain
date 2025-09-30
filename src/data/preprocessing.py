import pandas as pd
import numpy as np
import re
import emoji
import unidecode
from nltk.tokenize import word_tokenize
import spacy
from sklearn.preprocessing import MultiLabelBinarizer
import os

class TextPreprocessor:
    def __init__(self):
        """初始化文本预处理器"""
        # 加载西班牙语模型
        try:
            self.nlp = spacy.load('es_core_news_md')
        except:
            print("请先安装西班牙语模型: python -m spacy download es_core_news_md")
            self.nlp = None
        
        # 初始化标签二值化器
        self.mlb = MultiLabelBinarizer()
        
    def check_null_values(self, df):
        """
        检查数据集中的空值
        Args:
            df: 输入数据框
        Returns:
            空值统计信息
        """
        # 检查每列的空值数量
        null_counts = df.isnull().sum()
        
        # 检查空字符串
        empty_strings = df.apply(lambda x: (x == '').sum() if x.dtype == 'object' else 0)
        
        # 合并统计信息
        null_stats = pd.DataFrame({
            'Null Values': null_counts,
            'Empty Strings': empty_strings,
            'Total Missing': null_counts + empty_strings
        })
        
        return null_stats
    
    def is_valid_label(self, label):
        """
        验证标签是否有效
        Args:
            label: 输入标签
        Returns:
            bool: 标签是否有效
        """
        # 标签应该是字符串且不是纯数字
        if not isinstance(label, str):
            return False
        if label.isdigit():
            return False
        # 标签应该只包含字母、数字和下划线
        if not re.match(r'^[a-zA-Z][a-zA-Z0-9_]*$', label):
            return False
        return True
        
    def clean_text(self, text):
        """
        清洗文本
        Args:
            text: 输入文本
        Returns:
            清洗后的文本
        """
        if not isinstance(text, str):
            return ""
            
        # 转换为小写
        text = text.lower()
        
        # 移除URL
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # 移除HTML标签
        text = re.sub(r'<.*?>', '', text)
        
        # 移除特殊字符和数字
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\d+', ' ', text)
        
        # 移除多余空格
        text = re.sub(r'\s+', ' ', text).strip()
        
        # 移除重音符号
        text = unidecode.unidecode(text)
        
        return text
    
    def process_dataset(self, file_path, is_train=True):
        """
        处理数据集
        Args:
            file_path: 数据文件路径
            is_train: 是否为训练集
        Returns:
            处理后的数据框
        """
        # 读取数据
        df = pd.read_csv(file_path)
        
        # 检查空值
        null_stats = self.check_null_values(df)
        print("\n数据集空值统计:")
        print(null_stats)
        
        # 删除完全为空的行
        original_len = len(df)
        df = df.dropna(how='all')
        if len(df) < original_len:
            print(f"\n删除了 {original_len - len(df)} 行完全为空的数据")
        
        # 处理标签列的空值
        if 'label' in df.columns:
            # 统计空标签数量
            empty_labels = df['label'].isnull().sum() + (df['label'] == '').sum()
            if empty_labels > 0:
                print(f"\n发现 {empty_labels} 个空标签")
                # 可以选择删除空标签的行或者用特定值替换
                df = df.dropna(subset=['label'])
                print(f"删除了 {empty_labels} 行空标签数据")
        
        # 清洗文本
        df['cleaned_text'] = df['text'].apply(self.clean_text)
        
        # 计算文本长度
        df['text_length'] = df['cleaned_text'].str.len()
        
        # 如果是训练集，处理标签
        if is_train:
            # 将标签字符串分割成列表（处理多标签情况）
            df['label'] = df['label'].str.split(',')
            
            # 清理和验证标签
            df['label'] = df['label'].apply(lambda x: [label.strip() for label in x if self.is_valid_label(label.strip())] if isinstance(x, list) else [])
            
            # 记录无效标签
            invalid_labels = df[df['label'].apply(len) == 0]
            if len(invalid_labels) > 0:
                print(f"\n发现 {len(invalid_labels)} 条记录包含无效标签")
                print("这些记录将被移除")
                df = df[df['label'].apply(len) > 0]
            
            # 转换标签为多标签格式
            label_matrix = self.mlb.fit_transform(df['label'])
            label_df = pd.DataFrame(label_matrix, columns=self.mlb.classes_)
            
            # 合并特征
            df = pd.concat([df, label_df], axis=1)
            
            # 保存标签映射
            mapping_path = os.path.join(os.path.dirname(file_path), '..', 'processed', 'label_mapping.csv')
            # 创建标签映射DataFrame
            label_mapping_df = pd.DataFrame({
                'label_id': range(len(self.mlb.classes_)),
                'label_name': self.mlb.classes_
            })
            # 保存为CSV，不包含索引
            label_mapping_df.to_csv(mapping_path, index=False)
            print(f"\n标签映射已保存到: {mapping_path}")
            print(f"总共有 {len(self.mlb.classes_)} 个有效标签")
            print("\n标签列表:")
            print(sorted(self.mlb.classes_))
        
        return df

def main():
    # 设置文件路径
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    processed_dir = os.path.join(base_dir, 'data', 'processed')
    
    # 创建输出目录
    os.makedirs(processed_dir, exist_ok=True)
    
    # 初始化预处理器
    preprocessor = TextPreprocessor()
    
    # 处理训练集
    print("\n开始处理训练集...")
    train_file = os.path.join(processed_dir, 'train.csv')
    train_df = preprocessor.process_dataset(train_file, is_train=True)
    train_output = os.path.join(processed_dir, 'processed_train.csv')
    train_df.to_csv(train_output, index=False)
    print(f"训练集处理完成，保存至: {train_output}")
    
    # 处理验证集
    print("\n开始处理验证集...")
    val_file = os.path.join(processed_dir, 'val.csv')
    val_df = preprocessor.process_dataset(val_file, is_train=True)  # 改为True以创建标签列
    val_output = os.path.join(processed_dir, 'processed_val.csv')
    val_df.to_csv(val_output, index=False)
    print(f"验证集处理完成，保存至: {val_output}")
    
    # 处理测试集
    print("\n开始处理测试集...")
    test_file = os.path.join(processed_dir, 'test.csv')
    test_df = preprocessor.process_dataset(test_file, is_train=True)  # 改为True以创建标签列
    test_output = os.path.join(processed_dir, 'processed_test.csv')
    test_df.to_csv(test_output, index=False)
    print(f"测试集处理完成，保存至: {test_output}")
    
    # 打印处理后的数据统计
    print(f"\n处理后的数据量:")
    print(f"训练集: {len(train_df)} 条")
    print(f"验证集: {len(val_df)} 条")
    print(f"测试集: {len(test_df)} 条")
    
    # 打印标签分布
    print("\n标签分布:")
    label_columns = [col for col in train_df.columns if col not in ['id', 'text', 'cleaned_text', 'category', 'label', 'text_length']]
    
    def print_label_distribution(name, df):
        print(f"\n{name}标签分布:")
        for label in label_columns:
            if label in df.columns:
                count = df[label].sum()
                print(f"{label:<30} {count:>8} ({count/len(df)*100:.2f}%)")
    
    print_label_distribution("训练集", train_df)
    print_label_distribution("验证集", val_df)
    print_label_distribution("测试集", test_df)

if __name__ == "__main__":
    main() 