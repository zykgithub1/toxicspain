import os
import pandas as pd
from augment_data import DeepSeekAugmenter
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def test_simple_augmentation():
    # 测试样例 - 选择三个不同类型的标签
    test_cases = [
        {
            "text": "Hoy he tocado fondo así que googleé métodos suicidas y me acobardé leyendo sobre colgarme me asustó leer muy oscuro y estoy jodidamente deprimido",
            "label": "suicide_risk"
        },
        {
            "text": "Te voy a matar si sigues molestando a mi hermana, sé dónde vives y dónde trabajas",
            "label": "threats_coercion"
        },
        {
            "text": "Vendo pastillas mágicas que te hacen perder 20 kilos en una semana sin dieta ni ejercicio",
            "label": "scams"
        }
    ]
    
    # 初始化增强器
    augmenter = DeepSeekAugmenter()
    
    # 存储所有生成的数据
    all_generated_data = []
    
    # 测试每个样例
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*80}")
        print(f"测试样例 {i}:")
        print(f"标签: {test_case['label']}")
        print(f"原始文本: {test_case['text']}")
        print('-'*80)
        
        try:
            # 生成增强文本
            generated_texts = augmenter.generate_text(test_case['text'], test_case['label'])
            
            print(f"\n生成的文本 (共 {len(generated_texts)} 条):")
            for j, text in enumerate(generated_texts, 1):
                print(f"\n{j}. {text}")
                # 保存生成的数据
                all_generated_data.append({
                    'id': len(all_generated_data) + 1,
                    'text': text,
                    'category': 'censorship',
                    'label': test_case['label']
                })
                
        except Exception as e:
            print(f"处理样例 {i} 时出错: {str(e)}")
        
        print(f"\n{'='*80}")
    
    # 保存生成的数据
    if all_generated_data:
        output_dir = os.path.join('data', 'augmented')
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, 'test_augmented.csv')
        
        df = pd.DataFrame(all_generated_data)
        df.to_csv(output_file, index=False)
        print(f"\n生成的数据已保存到: {output_file}")
        print(f"总共生成 {len(all_generated_data)} 条数据")

if __name__ == "__main__":
    test_simple_augmentation() 