import pandas as pd
import numpy as np
import os

def process_stage_1_and_2(df):
    """
    第一阶段：指标量化 (Risk, Urgency, Necessity)
    第二阶段：权重构建与优先级排序
    """
    print("正在执行 [阶段一: 指标量化]...")
    
    # === 1. 错分风险 (Risk) ===
    df['risk_score'] = (1 - df['max_prob']) * 100
    # 惩罚机制：模糊数据增加风险分
    df.loc[df['flag'] == '多类别特征(multi-topic)', 'risk_score'] += 30
    df.loc[df['flag'] == '无法归类(unclassifiable)', 'risk_score'] += 50
    df['risk_score'] = df['risk_score'].clip(upper=100) # 最高100分

    # === 2. 紧急程度 (Urgency) ===
    urgent_keywords = ['紧急', '加急', '限期', '尽快', '突发', '马上', '立即', '优先', '暂缓']
    def get_urgency(text):
        count = sum(1 for kw in urgent_keywords if kw in str(text))
        return min(count * 35, 100) # 每个词35分，封顶100分
    df['urgency_score'] = df['text_sample'].apply(get_urgency)

    # === 3. 复核必要性 (Necessity) ===
    fund_keywords = ['资金', '拨款', '预算', '投资', '补贴', '融资', '万元', '亿元', '金额', '拨付']
    high_risk_topics = ['企业投资类', '地区收入类'] 
    
    def get_necessity(row):
        score = 0
        text = str(row['text_sample'])
        topic = str(row['hard_label'])
        
        if any(kw in text for kw in fund_keywords):
            score += 60
        if topic in high_risk_topics:
            score += 40
        return min(score, 100)
    
    df['necessity_score'] = df.apply(get_necessity, axis=1)

    print("正在执行 [阶段二: AHP权重构建与排序]...")
    # === 4. 权重构建与总分计算 ===
    # 基于 AHP 得到的权重: 风险 0.35, 紧急 0.30, 必要性 0.35
    w_r, w_u, w_n = 0.35, 0.30, 0.35
    df['total_priority_score'] = (
        df['risk_score'] * w_r + 
        df['urgency_score'] * w_u + 
        df['necessity_score'] * w_n
    )
    
    # 按总分降序排列（分数越高，越需要优先复核）
    df = df.sort_values(by='total_priority_score', ascending=False).reset_index(drop=True)
    
    # 划分等级：前25%高，中间35%中，剩下40%低
    n = len(df)
    high_cutoff = int(n * 0.25)
    med_cutoff = int(n * 0.60)
    
    levels = []
    for i in range(n):
        if i < high_cutoff:
            levels.append('高优先级(必须复核)')
        elif i < med_cutoff:
            levels.append('中优先级(抽样复核)')
        else:
            levels.append('低优先级(自动归档)')
    df['review_level'] = levels
    
    return df

def process_stage_3(df):
    """
    第三阶段：统筹优化模型（基于0-1规划的场景模拟）
    """
    print("正在执行 [阶段三: 统筹优化模型与场景模拟]...")
    total_docs = len(df)
    
    # 提取高危文件总数，用于计算漏网惩罚
    high_risk_total = len(df[df['review_level'] == '高优先级(必须复核)'])
    
    # 模拟三种约束场景的人力容量 (Capacity)
    scenarios = {
        '场景A (紧缩:复核15%)': int(total_docs * 0.15),
        '场景B (平衡:复核40%)': int(total_docs * 0.40),
        '场景C (宽松:复核70%)': int(total_docs * 0.70)
    }
    
    # 假设参数：复核一份成本=10元，漏审一份高危文件惩罚=100元
    cost_per_review = 10
    penalty_per_miss = 100
    
    results = []
    for name, capacity in scenarios.items():
        # 基于贪心算法（0-1规划的最优解），优先复核排在前面的高危文件
        reviewed_high = min(capacity, high_risk_total)
        missed_high = high_risk_total - reviewed_high
        
        # 计算综合成本 Z
        review_cost = capacity * cost_per_review
        penalty_cost = missed_high * penalty_per_miss
        total_cost = review_cost + penalty_cost
        
        results.append({
            '场景名称': name,
            '最大复核配额 (C)': capacity,
            '成功拦截高危文件': reviewed_high,
            '漏网的高危文件数': missed_high,
            '直接复核成本(元)': review_cost,
            '漏网惩罚成本(元)': penalty_cost,
            '综合总成本 Z(元)': total_cost
        })
        
    scenario_df = pd.DataFrame(results)
    return scenario_df

if __name__ == "__main__":
    # --- 1. 设置跨文件夹的输入路径 ---
    input_dir = r"questiontwo\test"
    input_path = os.path.join(input_dir, 'classification_result_q2_fuzzy.csv')
    
    # --- 2. 设置当前脚本所在的输出路径 ---
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(current_dir, 'review_priority_q3.csv')
    
    if not os.path.exists(input_path):
        print(f"❌ 找不到文件：\n{input_path}\n请检查上一问是否已成功生成该文件。")
    else:
        # 读取数据
        df = pd.read_csv(input_path)
        
        # 执行三个阶段
        df_scored = process_stage_1_and_2(df)
        scenario_df = process_stage_3(df_scored)
        
        # 保存结果到当前目录
        df_scored.to_csv(output_path, index=False, encoding='utf-8-sig')
        
        print(f"\n✅ 优先级排序与得分结果已保存至当前目录:\n{output_path}")
        
        # 打印可以直接放到论文里的表格
        print("\n================== 论文表格素材：三种资源约束场景模拟对比 ==================")
        print(scenario_df.to_markdown(index=False))
        print("==========================================================================")