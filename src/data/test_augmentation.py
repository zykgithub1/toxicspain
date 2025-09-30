import os
from augment_data import DeepSeekAugmenter
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def test_augmentation():
    # 测试样例
    test_cases = [
        {
            "text": "Hoy he tocado fondo así que googleé métodos suicidas y me acobardé leyendo sobre colgarme me asustó leer muy oscuro y estoy jodidamente deprimido alguien más quiere morir pero no puedo pasar por todo el proceso",
            "label": "suicide_risk"
        },
        {
            "text": "Siento que es suicida odio tanto mi vida",
            "label": "suicide_risk"
        },
        {
            "text": "El orto es un acto oscuro y prohibido que me llena de morbo y deseo por lo desconocido",
            "label": "graphic_descriptions"
        }
    ]
    
    # 初始化增强器
    augmenter = DeepSeekAugmenter()
    
    # 测试每个样例
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*80}")
        print(f"测试样例 {i}:")
        print(f"原始文本: {test_case['text']}")
        print(f"标签: {test_case['label']}")
        print('-'*80)
        
        try:
            # 生成增强文本
            generated_texts = augmenter.generate_text(test_case['text'], test_case['label'])
            
            # 打印结果
            print(f"\n生成的文本 (共 {len(generated_texts)} 条):")
            for j, text in enumerate(generated_texts, 1):
                print(f"\n{j}. {text}")
                
        except Exception as e:
            print(f"处理样例 {i} 时出错: {str(e)}")
        
        print(f"\n{'='*80}")

if __name__ == "__main__":
    test_augmentation() 