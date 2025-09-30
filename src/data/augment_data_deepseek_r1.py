import os
import json
import pandas as pd
import time
from typing import List, Dict
from openai import OpenAI
from tqdm import tqdm
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_augmentation_r1.log'),
        logging.StreamHandler()
    ]
)

PROMPT_TEMPLATE = '''你是一个专业的西班牙语数据增强专家，任务是根据输入的文本和标签生成多样化的新数据。请遵循以下要求：
1. **语言要求**：
   - 所有生成的文本必须是地道的西班牙语
   - 使用西班牙语中常见的表达方式和习语
   - 保持文本的自然流畅性
   - 保持西班牙语的语言特点
   - 确保文本符合西班牙语表达习惯
请对以下西班牙语文本进行四种数据增强，并按JSON格式返回结果：
    1. 同义词替换：保持原意不变，替换部分词语。
    2. 回译：将文本翻译成英语，然后再翻译回西班牙语，生成语法等价，语义一致但表达不同的句子。
    3. 噪声注入：随机删除,添加不影响整体语义的词。
    4. 句法重构：调整句子结构（如主动→被动，改变从句位置），利用西班牙语灵活的语序。
    输入文本：{text}
    标签：{label}
    
    请严格只返回如下JSON格式内容，不要添加任何解释、代码块标记（如```json），也不要输出多余内容：
    {{
        "synonym": ["版本1", "版本2", "版本3"],
        "backtranslation": ["版本1", "版本2", "版本3"],
        "Noise_injection": ["版本1", "版本2", "版本3"],
        "reconstruction": ["版本1", "版本2", "版本3"]
    }}'''

class DeepSeekR1Augmenter:
    def __init__(self, api_key: str = "sk-c23a2f34535442df9d4f5927bc08f871"):
        self.client = OpenAI(
            api_key=api_key or os.getenv('DEEPSEEK_API_KEY'),
            base_url="https://api.deepseek.com"
        )

    def call_api(self, text: str, label: str) -> dict:
        prompt = PROMPT_TEMPLATE.format(text=text, label=label)
        try:
            response = self.client.chat.completions.create(
                model="deepseek-reasoner",
                messages=[{"role": "user", "content": prompt}],
                stream=False
            )
            result = response.choices[0].message.content
            # 自动去除代码块包裹
            result = result.strip()
            if result.startswith('```json'):
                result = result[7:]
            if result.endswith('```'):
                result = result[:-3]
            result = result.strip()
            return json.loads(result)
        except Exception as e:
            logging.error(f"API调用或解析失败: {str(e)}\n原始返回: {locals().get('result', '')}")
            return {}

    def augment(self, text: str, label: str) -> List[Dict]:
        data = self.call_api(text, label)
        results = []
        for key in ["synonym", "backtranslation", "Noise_injection", "reconstruction"]:
            for item in data.get(key, []):
                results.append({
                    'text': item,
                    'label': label,
                    'category': 'censorship',
                    'augment_type': key
                })
        return results

def load_augmentation_config() -> List[Dict]:
    config_path = '/home/yikai/workspa/toxicSpan/data/analysis/labels_to_augment.json'
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_augmented_data(new_data: List[Dict], output_path: str):
    new_df = pd.DataFrame(new_data)
    new_df.to_csv(output_path, index=False)
    logging.info(f"增强数据已保存到: {output_path}")

def main():
    base_dir = '/home/yikai/workspa/toxicSpan'
    input_file = os.path.join(base_dir, 'data', 'processed', 'train_final.csv')
    output_file = os.path.join(base_dir, 'data', 'augmented', 'augmented_only_r1.csv')
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    original_df = pd.read_csv(input_file)
    logging.info(f"已加载原始数据，共 {len(original_df)} 条记录")
    augmentation_config = load_augmentation_config()
    logging.info(f"需要增强 {len(augmentation_config)} 个标签")
    augmenter = DeepSeekR1Augmenter()
    new_data = []
    for label_info in tqdm(augmentation_config, desc="正在生成数据"):
        label = label_info['label']
        needed_count = label_info['needed_count']
        logging.info(f"开始处理标签: {label}")
        logging.info(f"目标生成数量: {needed_count}")
        label_texts = original_df[original_df['label'].str.contains(label, na=False)]['text'].tolist()
        logging.info(f"找到 {len(label_texts)} 条原始文本")
        for i, text in enumerate(label_texts, 1):
            logging.info(f"处理原始文本 {i}/{len(label_texts)}:")
            logging.info(f"原文: {text}")
            generated = augmenter.augment(text, label)
            logging.info(f"生成了 {len(generated)} 条新文本:")
            batch_data = []  # 存储当前批次的数据
            for j, item in enumerate(generated, 1):
                if len([d for d in new_data if d['label'] == label]) >= needed_count:
                    break
                logging.info(f"{j}. [{item['augment_type']}] {item['text']}")
                item['id'] = len(new_data) + len(batch_data) + 1
                batch_data.append(item)
            
            # 将当前批次的数据添加到总数据中
            new_data.extend(batch_data)
            
            # 每处理10条原始文本（约120条生成数据）保存一次
            if i % 10 == 0:
                save_augmented_data(new_data, output_file)
                logging.info(f"已处理 {i} 条原始文本，保存当前进度，总计生成 {len(new_data)} 条新数据")
            
            current_label_count = len([d for d in new_data if d['label'] == label])
            logging.info(f"当前标签已生成: {current_label_count} / {needed_count}")
            if current_label_count >= needed_count:
                logging.info(f"已达到目标数量，停止生成当前标签")
                break
            time.sleep(1)
    
    # 最后保存一次，确保所有数据都已保存
    save_augmented_data(new_data, output_file)
    logging.info("数据增强完成！")
    logging.info(f"新增数据量: {len(new_data)}")
    logging.info(f"增强数据已保存到: {output_file}")
    logging.info("各标签生成统计:")
    for label in set(d['label'] for d in new_data):
        count = len([d for d in new_data if d['label'] == label])
        logging.info(f"{label:<30} {count:>8}")

if __name__ == "__main__":
    main() 