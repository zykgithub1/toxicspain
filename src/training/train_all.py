import os
import sys
import subprocess
import time
from datetime import datetime

def run_training(script_name):
    print(f"\n=== 开始训练 {script_name} ===")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 直接运行训练脚本，输出到控制台
    process = subprocess.Popen(
        f"python src/training/{script_name}",
        shell=True
    )
    process.wait()
    
    print(f"训练完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 检查训练是否成功完成
    return process.returncode == 0

def main():
    # 训练脚本列表
    training_scripts = [
        "train_beto.py",        # BETO (使用ToxicSpanModel架构)
        "train_roberta.py",     # RoBERTa-BNE
        "train_xlm_roberta.py", # XLM-RoBERTa
        "train_mbert.py",       # mBERT
        "train_ensemble.py"     # 集成模型
    ]
    
    # 记录总体训练开始时间
    start_time = time.time()
    print(f"\n=== 开始全部模型训练 ===")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"将要训练的模型: {len(training_scripts)}个")
    for script in training_scripts:
        print(f"- {script}")
    
    # 顺序训练每个模型
    success_count = 0
    for script in training_scripts:
        if run_training(script):
            success_count += 1
        else:
            print(f"\n警告: {script} 训练可能出现问题")
    
    # 计算总训练时间
    total_time = time.time() - start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    
    print(f"\n=== 全部训练完成 ===")
    print(f"总共训练时间: {hours}小时{minutes}分钟")
    print(f"成功完成: {success_count}/{len(training_scripts)} 个模型")

if __name__ == "__main__":
    main() 