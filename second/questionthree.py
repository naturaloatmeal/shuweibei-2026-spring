import pandas as pd
import numpy as np
import re
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

print("正在读取数据...")
path_csv2 = r"second\questionthree\csv2.csv"
path_csv3 = r"second\questionthree\csv3.csv"

def load_csv(path):
    try:
        return pd.read_csv(path, encoding='utf-8-sig')
    except:
        return pd.read_csv(path, encoding='gbk')

df2 = load_csv(path_csv2)
df3 = load_csv(path_csv3)
df = pd.concat([df2, df3], ignore_index=True)

df['content'] = df['content'].fillna('')
df['filename'] = df['filename'].fillna('')
df['最大置信度'] = pd.to_numeric(df['最大置信度'], errors='coerce').fillna(0.5)
df['数据状态诊断'] = df['数据状态诊断'].fillna('')

print("正在提取并量化评价指标...")

urgency_kw = re.compile(r'急|马上|限期|时效|尽快|立即|通知')
df['紧急程度_原始'] = df['content'].apply(lambda x: len(urgency_kw.findall(str(x))))
df['紧急程度_原始'] += df['filename'].apply(lambda x: 2 if '急' in str(x) or '通知' in str(x) else 0)

df['错分风险_原始'] = 1.0 - df['最大置信度']
df.loc[df['数据状态诊断'].str.contains('冲突|模糊|异常|无法', na=False), '错分风险_原始'] += 0.3

finance_kw = re.compile(r'资金|拨款|预算|补贴|项目|分配|财政|金额|报销|发放')
df['复核必要性_原始'] = df['content'].apply(lambda x: len(finance_kw.findall(str(x))))

df['预计人工耗时'] = 0.05 + (df['content'].str.len() / 5000) * 0.2
df['预计人工耗时'] = df['预计人工耗时'].clip(upper=0.5)

def min_max_normalize(col):
    col_min, col_max = col.min(), col.max()
    if col_max == col_min:
        return np.ones(len(col))
    
    return (col - col_min) / (col_max - col_min) + 0.01

df['紧急程度'] = min_max_normalize(df['紧急程度_原始'])
df['错分风险'] = min_max_normalize(df['错分风险_原始'])
df['复核必要性'] = min_max_normalize(df['复核必要性_原始'])

print("正在计算 AHP-熵权组合权重...")
data_matrix = df[['紧急程度', '错分风险', '复核必要性']].values
 
A = np.array([
    [1,   1/2, 1/3],
    [2,   1,   1/2],
    [3,   2,   1]
])
eigval, eigvec = np.linalg.eig(A)
max_eigval_idx = np.argmax(np.real(eigval))
ahp_weights = np.real(eigvec[:, max_eigval_idx])
ahp_weights = ahp_weights / np.sum(ahp_weights) 

P = data_matrix / data_matrix.sum(axis=0)
e = - (1 / np.log(len(df))) * np.sum(P * np.log(P), axis=0)
d = 1 - e
entropy_weights = d / np.sum(d)

alpha = 0.5
final_weights = alpha * ahp_weights + (1 - alpha) * entropy_weights
print(f"最终合成权重 -> 紧急程度: {final_weights[0]:.4f}, 错分风险: {final_weights[1]:.4f}, 复核必要性: {final_weights[2]:.4f}")

df['综合评分'] = np.dot(data_matrix, final_weights)

quantiles = df['综合评分'].quantile([0.4, 0.8])
def get_level(score):
    if score >= quantiles[0.8]: return '高'
    elif score >= quantiles[0.4]: return '中'
    else: return '低'
    
df['优先级等级'] = df['综合评分'].apply(get_level)


df_sorted = df.sort_values(by='综合评分', ascending=False).reset_index(drop=True)

scenarios = {
    'S1': {'hours': 60, 'auto_limit': 1200, 'manual_limit': 200},
    'S2': {'hours': 80, 'auto_limit': 1500, 'manual_limit': 300},
    'S3': {'hours': 100, 'auto_limit': 1800, 'manual_limit': 400}
}

results = {}

for s_name, limits in scenarios.items():
    print(f"\n正在模拟场景 {s_name} 的资源分配...")
    
    current_hours = 0.0
    manual_count = 0
    auto_count = 0
    
    df_sorted[f'{s_name}_处理方式'] = '积压搁置'
    
    for idx, row in tqdm(df_sorted.iterrows(), total=len(df_sorted), desc=f"Scenario {s_name}"):
        time_needed = row['预计人工耗时']
        
        if manual_count < limits['manual_limit'] and (current_hours + time_needed) <= limits['hours']:
            df_sorted.at[idx, f'{s_name}_处理方式'] = '人工复核'
            manual_count += 1
            current_hours += time_needed
        
        elif auto_count < limits['auto_limit']:
            df_sorted.at[idx, f'{s_name}_处理方式'] = '自动归档'
            auto_count += 1
            
    results[s_name] = {
        '人工复核文件数': manual_count,
        '人工复核总耗时': current_hours,
        '自动归档文件数': auto_count,
        '高危遗漏文件数': len(df_sorted[(df_sorted['优先级等级']=='高') & (df_sorted[f'{s_name}_处理方式']=='积压搁置')])
    }


print("\n" + "="*50)
print(" 最终统筹调度结果 (场景约束对比)")
print("="*50)
for s_name, res in results.items():
    print(f"[{s_name} 场景]")
    print(f" - 自动归档处理: {res['自动归档文件数']} 份文件")
    print(f" - 人工干预处理: {res['人工复核文件数']} 份文件")
    print(f" - 人工共计耗时: {res['人工复核总耗时']:.2f} 小时")
    print(f" - (高危积压量: {res['高危遗漏文件数']} 份)")
    print("-" * 30)


output_path = r"second\questionthree\Result_Model.csv"

drop_cols = ['紧急程度_原始', '错分风险_原始', '复核必要性_原始', '紧急程度', '错分风险', '复核必要性']
df_sorted.drop(columns=drop_cols, inplace=True, errors='ignore')

df_sorted.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\n✅ 数据已处理完毕并导出至：{output_path}")