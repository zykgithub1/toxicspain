import pandas as pd
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def count_words(text):
    """统计文本中的单词数量"""
    if pd.isna(text):
        return 0
    return len(str(text).split())

def main():
    # 读取数据
    input_file = 'data/augmented/augmented_only_r1.csv'
    output_file = 'data/augmented/augmented_only_r1_filtered.csv'
    
    df = pd.read_csv(input_file)
    logging.info(f"原始数据总条数: {len(df)}")
    
    # 统计每个句子的单词数
    df['word_count'] = df['text'].apply(count_words)
    
    # 统计短句子
    short_sentences = df[df['word_count'] < 7]
    logging.info(f"短句子（<7个单词）数量: {len(short_sentences)}")
    
    # 按增强类型统计短句子
    logging.info("\n按增强类型统计短句子:")
    for aug_type in short_sentences['augment_type'].unique():
        count = len(short_sentences[short_sentences['augment_type'] == aug_type])
        logging.info(f"{aug_type}: {count}条")
    
    # 过滤掉短句子
    filtered_df = df[df['word_count'] >= 7]
    logging.info(f"\n过滤后剩余数据条数: {len(filtered_df)}")
    
    # 保存过滤后的数据
    filtered_df = filtered_df.drop('word_count', axis=1)  # 删除临时列
    filtered_df.to_csv(output_file, index=False)
    logging.info(f"过滤后的数据已保存到: {output_file}")

if __name__ == "__main__":
    main() 