import os
import json
import pandas as pd
import time
from typing import List, Dict, Tuple
from openai import OpenAI
from tqdm import tqdm
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_augmentation.log'),
        logging.StreamHandler()
    ]
)

class DeepSeekAugmenter:
    def __init__(self, api_key: str = "sk-c23a2f34535442df9d4f5927bc08f871"):
        """
        初始化DeepSeek数据增强器
        
        Args:
            api_key: DeepSeek API密钥
        """
        self.client = OpenAI(
            api_key=api_key or os.getenv('DEEPSEEK_API_KEY'),
            base_url="https://api.deepseek.com"
        )
        
        # 基础提示词模板
        self.base_prompt = """你是一个专业的西班牙语数据增强专家，任务是根据输入的文本和标签生成多样化的新数据。请遵循以下要求：

1. **语言要求**：
   - 所有生成的文本必须是地道的西班牙语
   - 使用西班牙语中常见的表达方式和习语
   - 保持文本的自然流畅性

2. **增强类型**：
   a) 内容相关增强（10条）：
      - 保持原文本的核心主题和情感
      - 使用同义词替换、句式变换
      - 保持西班牙语的语言特点
   
   b) 标签泛化增强（10条）：
      - 保持标签的语义特征
      - 使用不同的场景和表达方式
      - 确保文本符合西班牙语表达习惯

3. **输入信息**：
   - 原文："{input_text}"
   - 标签："{input_label}"

4. **生成要求**：
   - 保持文本的语义一致性
   - 维持情感强度
   - 使用多样化的句式结构
   - 避免重复和模板化表达

5. **输出格式**：
   # 内容相关增强（标签：{input_label}）
   1. [生成句1]
   2. [生成句2]
   ...
   10. [生成句10]

   # 标签泛化增强（标签：{input_label}）
   1. [生成句1]
   2. [生成句2]
   ...
   10. [生成句10]

请确保所有生成的文本都是地道的西班牙语，符合西班牙语的语言习惯和表达方式。"""

    def parse_generated_text(self, text: str) -> Tuple[List[str], List[str]]:
        """
        解析生成的文本，提取相关增强和泛化增强的句子
        
        Args:
            text: 生成的原始文本
        Returns:
            Tuple[List[str], List[str]]: (相关增强句子列表, 泛化增强句子列表)
        """
        related_texts = []
        general_texts = []
        
        try:
            # 分割两部分内容
            parts = text.split("# 同标签泛化增强")
            if len(parts) != 2:
                raise ValueError("生成的文本格式不正确")
                
            # 提取相关增强文本
            related_part = parts[0].split("# 输入文本相关增强")[1]
            related_lines = [line.strip() for line in related_part.split('\n') 
                           if line.strip() and line.strip()[0].isdigit()]
            
            # 提取泛化增强文本
            general_part = parts[1]
            general_lines = [line.strip() for line in general_part.split('\n') 
                           if line.strip() and line.strip()[0].isdigit()]
            
            # 处理文本，去除引号并过滤掉非西班牙语的解释文本
            def clean_text(line):
                # 提取数字后的文本
                text = line.split('.', 1)[1].strip()
                # 去除引号
                text = text.strip('"')
                # 如果文本包含中文字符，返回空字符串
                if any('\u4e00' <= char <= '\u9fff' for char in text):
                    return ''
                return text
            
            # 应用清理并过滤掉空文本
            related_texts = [clean_text(line) for line in related_lines]
            general_texts = [clean_text(line) for line in general_lines]
            
            # 过滤掉空字符串
            related_texts = [text for text in related_texts if text]
            general_texts = [text for text in general_texts if text]
            
        except Exception as e:
            logging.error(f"解析生成文本时出错: {str(e)}")
            return [], []
            
        return related_texts, general_texts
        
    def generate_text(self, text: str, label: str) -> List[str]:
        """
        使用DeepSeek API生成增强文本
        
        Args:
            text: 原始文本
            label: 标签
        Returns:
            生成的文本列表
        """
        prompt = self.base_prompt.format(input_text=text, input_label=label)
        
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": "You are a Spanish person who has lived in various parts of Spain. You understand the local customs and language styles of each region. You are good at both standard Spanish and Mandarin. You are now going to help me complete the Spanish data enhancement."},
                    {"role": "user", "content": prompt}
                ],
                stream=False
            )
            
            # 获取生成的文本
            generated_text = response.choices[0].message.content
            
            # 解析生成的文本
            related_texts, general_texts = self.parse_generated_text(generated_text)
            
            # 合并所有生成的文本
            return related_texts + general_texts
            
        except Exception as e:
            logging.error(f"生成文本时出错: {str(e)}")
            return []

def load_augmentation_config() -> List[Dict]:
    """
    加载需要增强的标签配置
    """
    config_path = os.path.join('data', 'analysis', 'labels_to_augment.json')
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_augmented_data(new_data: List[Dict], output_path: str):
    """
    保存增强后的数据
    """
    # 只保存新生成的数据
    new_df = pd.DataFrame(new_data)
    new_df.to_csv(output_path, index=False)
    logging.info(f"增强数据已保存到: {output_path}")

def main():
    # 设置文件路径
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    input_file = os.path.join(base_dir, 'data', 'raw', 'train.csv')
    output_file = os.path.join(base_dir, 'data', 'augmented', 'augmented_only.csv')
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # 读取原始数据
    original_df = pd.read_csv(input_file)
    print(f"\n已加载原始数据，共 {len(original_df)} 条记录")
    
    # 加载需要增强的标签配置
    augmentation_config = load_augmentation_config()
    print(f"需要增强 {len(augmentation_config)} 个标签")
    
    # 初始化增强器
    augmenter = DeepSeekAugmenter()
    
    # 存储新生成的数据
    new_data = []
    
    # 对每个需要增强的标签进行处理
    for label_info in tqdm(augmentation_config, desc="正在生成数据"):
        label = label_info['label']
        needed_count = label_info['needed_count']
        
        print(f"\n{'='*80}")
        print(f"开始处理标签: {label}")
        print(f"目标生成数量: {needed_count}")
        print('='*80)
        
        # 获取该标签的所有原始文本
        label_texts = original_df[original_df['label'].str.contains(label, na=False)]['text'].tolist()
        print(f"找到 {len(label_texts)} 条原始文本")
        
        # 对每个原始文本进行增强
        for i, text in enumerate(label_texts, 1):
            print(f"\n处理原始文本 {i}/{len(label_texts)}:")
            print(f"原文: {text}")
            print('-'*40)
            
            # 生成新文本
            generated_texts = augmenter.generate_text(text, label)
            
            print(f"\n生成了 {len(generated_texts)} 条新文本:")
            # 将生成的文本添加到新数据中
            for j, gen_text in enumerate(generated_texts, 1):
                if len([d for d in new_data if d['label'] == label]) >= needed_count:
                    break
                    
                print(f"{j}. {gen_text}")
                new_data.append({
                    'id': len(new_data) + 1,  # 从1开始的新ID
                    'text': gen_text,
                    'category': 'censorship',
                    'label': label
                })
            
            current_label_count = len([d for d in new_data if d['label'] == label])
            print(f"\n当前标签已生成: {current_label_count} / {needed_count}")
            
            if current_label_count >= needed_count:
                print(f"已达到目标数量，停止生成当前标签")
                break
            
            # 添加延时避免API限制
            time.sleep(1)
            
            # 定期保存进度
            if len(new_data) % 100 == 0:
                save_augmented_data(new_data, output_file)
                print(f"\n已保存当前进度，总计生成 {len(new_data)} 条新数据")
    
    # 最终保存
    save_augmented_data(new_data, output_file)
    
    print("\n数据增强完成！")
    print(f"新增数据量: {len(new_data)}")
    print(f"增强数据已保存到: {output_file}")
    
    # 打印每个标签的生成统计
    print("\n各标签生成统计:")
    print('-'*40)
    for label in set(d['label'] for d in new_data):
        count = len([d for d in new_data if d['label'] == label])
        print(f"{label:<30} {count:>8}")

if __name__ == "__main__":
    main() 