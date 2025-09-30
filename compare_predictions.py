import pandas as pd
import numpy as np

# 读取两个CSV文件
beto_pred = pd.read_csv('/home/yikai/workspa/toxicSpan/data/predictions/submission_beto.csv')
final_pred = pd.read_csv('/home/yikai/workspa/toxicSpan/data/predictions/submission_final.csv')

# 确保两个文件的行数相同
assert len(beto_pred) == len(final_pred), "两个文件的行数不一致！"

# 计算预测结果不同的样本数量
diff_mask = beto_pred['label'] != final_pred['label']
num_diff = diff_mask.sum()

print(f"总样本数: {len(beto_pred)}")
print(f"预测结果不同的样本数: {num_diff}")
print(f"差异比例: {num_diff/len(beto_pred)*100:.2f}%")

# 显示具体差异的样本
if num_diff > 0:
    print("\n预测结果不同的样本详情:")
    diff_samples = pd.DataFrame({
        'id': beto_pred['id'][diff_mask],
        'beto_label': beto_pred['label'][diff_mask],
        'final_label': final_pred['label'][diff_mask]
    })
    # 显示所有不同的样本
    pd.set_option('display.max_rows', None)  # 显示所有行
    pd.set_option('display.width', None)     # 不限制显示宽度
    print(diff_samples)
    
    # 保存结果到CSV文件
    diff_samples.to_csv('prediction_differences.csv', index=False)
    print("\n差异结果已保存到 prediction_differences.csv") 