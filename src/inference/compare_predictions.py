import pandas as pd
import sys

# 文件路径可根据需要修改
file1 = '../../data/predictions/submission_ensemble.csv'
file2 = '../../data/predictions/submission_final.csv'

df1 = pd.read_csv(file1)
df2 = pd.read_csv(file2)

# 检查id列是否一致
if not (df1['id'] == df2['id']).all():
    print('两个文件的id列不完全一致，无法逐行对比！')
    sys.exit(1)

# 比较label列
not_equal = (df1['label'] != df2['label'])
diff_count = not_equal.sum()
total = len(df1)

print(f'预测不一致的样本数: {diff_count} / {total}')
print(f'不一致比例: {diff_count/total:.2%}')

# 如需查看具体不一致的样本，可取消下方注释
# print(df1[not_equal]) 