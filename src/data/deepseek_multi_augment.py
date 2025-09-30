import os
import time
import logging
from typing import List
from openai import OpenAI

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('deepseek_multi_augment.log'),
        logging.StreamHandler()
    ]
)

class DeepSeekMultiAugmenter:
    def __init__(self, api_key: str = "sk-c23a2f34535442df9d4f5927bc08f871"):
        self.client = OpenAI(
            api_key=api_key or os.getenv('DEEPSEEK_API_KEY'),
            base_url="https://api.deepseek.com"
        )
        # 各增强方法的提示词
        self.prompts = {
            'synonym': '''你是一个专业的西班牙语同义词替换专家。请对给定的文本进行同义词替换，保持原意不变。\n\n输入文本："{input_text}"\n标签："{input_label}"\n\n要求：\n1. 只替换部分词语，保持句子结构基本不变\n2. 使用地道的西班牙语同义词\n3. 保持文本的语义和情感不变\n4. 生成5个不同的版本\n\n输出格式：\n1. [版本1]\n2. [版本2]\n3. [版本3]\n4. [版本4]\n5. [版本5]''',
            'backtranslation': '''你是一个专业的西班牙语翻译专家。请将给定的文本翻译成英语，然后再翻译回西班牙语。\n\n输入文本："{input_text}"\n标签："{input_label}"\n\n要求：\n1. 先翻译成英语\n2. 再将英语翻译回西班牙语\n3. 保持原意不变\n4. 生成5个不同的版本（使用不同的表达方式）\n\n输出格式：\n1. [版本1]\n2. [版本2]\n3. [版本3]\n4. [版本4]\n5. [版本5]''',
            'random_edit': '''你是一个专业的西班牙语文本编辑专家。请对给定的文本进行随机增删操作。\n\n输入文本："{input_text}"\n标签："{input_label}"\n\n要求：\n1. 随机删除一些词语\n2. 随机添加一些相关的词语\n3. 保持文本的主要意思不变\n4. 生成5个不同的版本\n\n输出格式：\n1. [版本1]\n2. [版本2]\n3. [版本3]\n4. [版本4]\n5. [版本5]'''
        }

    def parse_generated_text(self, text: str) -> List[str]:
        """
        解析生成的文本，提取增强后的句子
        """
        generated_texts = []
        try:
            lines = [line.strip() for line in text.split('\n') if line.strip() and line.strip()[0].isdigit()]
            def clean_text(line):
                text = line.split('.', 1)[1].strip()
                text = text.strip('"')
                if any('\u4e00' <= char <= '\u9fff' for char in text):
                    return ''
                return text
            generated_texts = [clean_text(line) for line in lines]
            generated_texts = [text for text in generated_texts if text]
        except Exception as e:
            logging.error(f"解析生成文本时出错: {str(e)}")
            return []
        return generated_texts

    def augment(self, text: str, label: str, method: str) -> List[str]:
        """
        使用指定方法进行数据增强
        method: 'synonym' | 'backtranslation' | 'random_edit'
        """
        if method not in self.prompts:
            raise ValueError(f"不支持的方法: {method}")
        prompt = self.prompts[method].format(input_text=text, input_label=label)
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": "You are a Spanish language expert for data augmentation."},
                    {"role": "user", "content": prompt}
                ],
                stream=False
            )
            generated_text = response.choices[0].message.content
            return self.parse_generated_text(generated_text)
        except Exception as e:
            logging.error(f"生成增强文本时出错: {str(e)}")
            return []

if __name__ == "__main__":
    augmenter = DeepSeekMultiAugmenter()
    # 示例
    text = "Este es un ejemplo de texto para aumentar."
    label = "toxic"
    print("同义词替换:", augmenter.augment(text, label, 'synonym'))
    print("回译:", augmenter.augment(text, label, 'backtranslation'))
    print("随机增删:", augmenter.augment(text, label, 'random_edit')) 