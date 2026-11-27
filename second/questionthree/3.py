import pandas as pd
import numpy as np
import re
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ================= 1. 数据读取与预处理 =================
print("正在读取数据...")
path_csv2 = r"second\questionthree\csv2.csv"
path_csv3 = r"second\questionthree\csv3.csv"

# 尝试兼容不同编码读取并合并
def load_csv(path):
    try:
        return pd.read_csv(path, encoding='utf-8-sig')
    except:
        return pd.read_csv(path, encoding='gbk')

df2 = load_csv(path_csv2)
df3 = load_csv(path_csv3)
df = pd.concat([df2, df3], ignore_index=True)

# 填补空值，防止计算报错
df['content'] = df['content'].fillna('')
df['filename'] = df['filename'].fillna('')
df['最大置信度'] = pd.to_numeric(df['最大置信度'], errors='coerce').fillna(0.5)
df['数据状态诊断'] = df['数据状态诊断'].fillna('')

# ================= 2. 真实指标量化 (替换随机数) =================
print("正在提取并量化评价指标...")

# (1) 紧急程度：根据内容和文件名中的“时效性”关键词统计
urgency_kw = re.compile(r'急|马上|限期|时效|尽快|立即|通知')
df['紧急程度_原始'] = df['content'].apply(lambda x: len(urgency_kw.findall(str(x))))
df['紧急程度_原始'] += df['filename'].apply(lambda x: 2 if '急' in str(x) or '通知' in str(x) else 0)

# (2) 错分风险：1 - 最大置信度。如果诊断结果有冲突模糊，风险加码
df['错分风险_原始'] = 1.0 - df['最大置信度']
df.loc[df['数据状态诊断'].str.contains('冲突|模糊|异常|无法', na=False), '错分风险_原始'] += 0.3

# (3) 复核必要性(涉及资金)：根据内容中的“资金/业务”关键词统计
finance_kw = re.compile(r'资金|拨款|预算|补贴|项目|分配|财政|金额|报销|发放')
df['复核必要性_原始'] = df['content'].apply(lambda x: len(finance_kw.findall(str(x))))

# (4) 预计人工耗时(小时)：基础耗时 + 根据文本长度动态计算，封顶 0.5 小时
df['预计人工耗时'] = 0.05 + (df['content'].str.len() / 5000) * 0.2
df['预计人工耗时'] = df['预计人工耗时'].clip(upper=0.5)

# 为了后续 AHP 和熵权法计算不出现量纲差异，将前三个指标归一化到 (0.01, 1) 之间
def min_max_normalize(col):
    col_min, col_max = col.min(), col.max()
    if col_max == col_min:
        return np.ones(len(col))
    # 加上 0.01 避免 0 值导致熵权法 log(0)
    return (col - col_min) / (col_max - col_min) + 0.01

df['紧急程度'] = min_max_normalize(df['紧急程度_原始'])
df['错分风险'] = min_max_normalize(df['错分风险_原始'])
df['复核必要性'] = min_max_normalize(df['复核必要性_原始'])

# ================= 3. AHP - 熵权组合赋权 =================
print("正在计算 AHP-熵权组合权重...")
data_matrix = df[['紧急程度', '错分风险', '复核必要性']].values

# 3.1 AHP 主观权重 
A = np.array([
    [1,   1/2, 1/3],
    [2,   1,   1/2],
    [3,   2,   1]
])
eigval, eigvec = np.linalg.eig(A)
max_eigval_idx = np.argmax(np.real(eigval))
ahp_weights = np.real(eigvec[:, max_eigval_idx])
ahp_weights = ahp_weights / np.sum(ahp_weights) 

# 3.2 熵权法 客观权重
P = data_matrix / data_matrix.sum(axis=0)
e = - (1 / np.log(len(df))) * np.sum(P * np.log(P), axis=0)
d = 1 - e
entropy_weights = d / np.sum(d)

# 3.3 组合权重 (假设主客观各占 50%)
alpha = 0.5
final_weights = alpha * ahp_weights + (1 - alpha) * entropy_weights
print(f"最终合成权重 -> 紧急程度: {final_weights[0]:.4f}, 错分风险: {final_weights[1]:.4f}, 复核必要性: {final_weights[2]:.4f}")

# ================= 4. 综合评分与分级 =================
# 计算综合得分
df['综合评分'] = np.dot(data_matrix, final_weights)

# 划分等级 (高: Top 20%, 中: 20%-60%, 低: Bottom 40%)
quantiles = df['综合评分'].quantile([0.4, 0.8])
def get_level(score):
    if score >= quantiles[0.8]: return '高'
    elif score >= quantiles[0.4]: return '中'
    else: return '低'
    
df['优先级等级'] = df['综合评分'].apply(get_level)

# ================= 5. 资源约束优化 (贪心算法模拟) =================
# 按综合评分降序排序，这是人工复核的“优先顺序”
df_sorted = df.sort_values(by='综合评分', ascending=False).reset_index(drop=True)

# 场景设置 [工时, 自动上限, 人工上限]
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
        
        # 优先填满人工复核 (得分高的优先)
        if manual_count < limits['manual_limit'] and (current_hours + time_needed) <= limits['hours']:
            df_sorted.at[idx, f'{s_name}_处理方式'] = '人工复核'
            manual_count += 1
            current_hours += time_needed
        # 人工满载后，尝试系统自动归档
        elif auto_count < limits['auto_limit']:
            df_sorted.at[idx, f'{s_name}_处理方式'] = '自动归档'
            auto_count += 1
            
    results[s_name] = {
        '人工复核文件数': manual_count,
        '人工复核总耗时': current_hours,
        '自动归档文件数': auto_count,
        '高危遗漏文件数': len(df_sorted[(df_sorted['优先级等级']=='高') & (df_sorted[f'{s_name}_处理方式']=='积压搁置')])
    }

# ================= 6. 输出结论 =================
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

# 导出最终结果
output_path = r"second\questionthree\Result_Model.csv"
# 去除掉中间运算的原始列，保持最终表干净
drop_cols = ['紧急程度_原始', '错分风险_原始', '复核必要性_原始', '紧急程度', '错分风险', '复核必要性']
df_sorted.drop(columns=drop_cols, inplace=True, errors='ignore')

df_sorted.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\n✅ 数据已处理完毕并导出至：{output_path}")