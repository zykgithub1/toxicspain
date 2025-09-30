import os
import logging
import json
from openai import OpenAI

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('test_deepseek_augment.log'),
        logging.StreamHandler()
    ]
)

def test_deepseek_augment():
    # 初始化OpenAI客户端
    client = OpenAI(api_key="sk-c23a2f34535442df9d4f5927bc08f871", base_url="https://api.deepseek.com")
    
    # 测试文本和标签
    test_text = "A lo mejor si trabajaran de verdad y no se metieran a robar trabajos"
    test_label = "ilegal_exploitation"
    
    # 整合三种数据增强方法的prompt
    prompt = f"""请对以下西班牙语文本进行三种数据增强，并按JSON格式返回结果：
    1. 同义词替换：保持原意不变，替换部分词语。
    2. 回译：将文本翻译成英语，然后再翻译回西班牙语。
    3. 随机增删：随机删除或添加词语，保持原意不变。
    
    输入文本：{test_text}
    标签：{test_label}
    
    请按以下JSON格式返回结果：
    {{
        "synonym": ["版本1", "版本2", "版本3", "版本4", "版本5"],
        "backtranslation": ["版本1", "版本2", "版本3", "版本4", "版本5"],
        "random_edit": ["版本1", "版本2", "版本3", "版本4", "版本5"]
    }}"""
    
    # 调用API
    messages = [{"role": "user", "content": prompt}]
    response = client.chat.completions.create(
        model="deepseek-reasoner",
        messages=messages
    )
    result = response.choices[0].message.content
    
    # 解析JSON结果
    try:
        result_json = json.loads(result)
        logging.info("同义词替换结果: %s", result_json.get("synonym", []))
        logging.info("回译结果: %s", result_json.get("backtranslation", []))
        logging.info("随机增删结果: %s", result_json.get("random_edit", []))
    except json.JSONDecodeError as e:
        logging.error("解析JSON结果时出错: %s", str(e))

if __name__ == "__main__":
    test_deepseek_augment() 