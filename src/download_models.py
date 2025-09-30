from transformers import AutoModel, AutoTokenizer
import os

def download_model(model_name, save_dir):
    print(f"\n开始下载模型: {model_name}")
    try:
        # 下载模型
        model = AutoModel.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 保存模型和分词器
        save_path = os.path.join(save_dir, model_name.split('/')[-1])
        os.makedirs(save_path, exist_ok=True)
        
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        
        print(f"模型 {model_name} 下载完成，保存在: {save_path}")
        return True
    except Exception as e:
        print(f"下载模型 {model_name} 时出错: {str(e)}")
        return False

def main():
    # 模型列表
    models = [
        "PlanTL-GOB-ES/roberta-large-bne",
        "xlm-roberta-large",
        "bert-base-multilingual-cased"
    ]
    
    # 创建保存目录
    save_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    os.makedirs(save_dir, exist_ok=True)
    
    # 下载每个模型
    success_count = 0
    for model_name in models:
        if download_model(model_name, save_dir):
            success_count += 1
    
    print(f"\n下载完成！成功下载 {success_count}/{len(models)} 个模型")

if __name__ == "__main__":
    main() 