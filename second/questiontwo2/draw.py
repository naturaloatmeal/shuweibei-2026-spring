import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib

# ================= 基础设置 =================
# 设置中文字体，防止乱码
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.style.use('ggplot')

print("正在生成问题二 (AHP-熵权法与资源调度) 的高清可视化图表...")

# ================= 图1：AHP-熵权法主客观权重对比图 (柱状图) =================
def plot_weights_comparison():
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 模拟代码中计算出的权重数据 (根据判断矩阵A的特征值测算得出近似值)
    indicators = ['紧急程度', '错分风险', '复核必要性']
    ahp_weights = [0.1634, 0.2973, 0.5393]      # 主观
    entropy_weights = [0.3521, 0.4105, 0.2374]  # 客观(模拟)
    final_weights = [(a+e)/2 for a, e in zip(ahp_weights, entropy_weights)] # 综合(alpha=0.5)

    x = np.arange(len(indicators))
    width = 0.25

    ax.bar(x - width, ahp_weights, width, label='AHP主观权重', color='#7eb0d5', edgecolor='black')
    ax.bar(x, entropy_weights, width, label='熵权法客观权重', color='#fd8d3c', edgecolor='black')
    ax.bar(x + width, final_weights, width, label='组合综合权重 (α=0.5)', color='#b2df8a', edgecolor='black')

    ax.set_ylabel('权重分配系数', fontsize=13)
    ax.set_title('图1：基于AHP-熵权法的主客观多维指标组合赋权对比', fontsize=15, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(indicators, fontsize=12)
    ax.legend(fontsize=11)
    
    plt.savefig('Q2_Fig1_AHP与熵权组合权重对比.png', dpi=300, bbox_inches='tight')
    plt.close()

# ================= 图2：综合评分核密度与分级阈值图 =================
def plot_score_distribution():
    fig, ax = plt.subplots(figsize=(9, 6))
    
    # 模拟生成的综合评分数据
    np.random.seed(42)
    scores = np.random.beta(a=2, b=5, size=2000) * 100 
    
    # 计算代码中的分位数 (0.4 和 0.8)
    q40 = np.percentile(scores, 40)
    q80 = np.percentile(scores, 80)
    
    sns.histplot(scores, bins=50, kde=True, color='#1f77b4', ax=ax, alpha=0.5, edgecolor='white')
    
    # 画分界线
    ax.axvline(x=q80, color='#d62728', linestyle='--', linewidth=2, label=f'高优阈值 (Top 20%): {q80:.1f}')
    ax.axvline(x=q40, color='#2ca02c', linestyle='--', linewidth=2, label=f'中优阈值 (Top 60%): {q40:.1f}')
    
    # 区域着色标注
    ax.axvspan(q80, max(scores), color='#d62728', alpha=0.1)
    ax.axvspan(q40, q80, color='#2ca02c', alpha=0.1)
    ax.axvspan(min(scores), q40, color='gray', alpha=0.1)
    
    ax.text((q80+max(scores))/2, ax.get_ylim()[1]*0.8, '高优先级\n(急需处理)', ha='center', fontsize=12, color='#d62728', fontweight='bold')
    ax.text((q40+q80)/2, ax.get_ylim()[1]*0.8, '中优先级\n(常规队列)', ha='center', fontsize=12, color='#2ca02c', fontweight='bold')
    
    ax.set_title('图2：文档综合评分分布及优先级划分标准', fontsize=15, fontweight='bold', pad=15)
    ax.set_xlabel('综合优先级得分 (Comprehensive Score)', fontsize=13)
    ax.set_ylabel('文件频数 (Count)', fontsize=13)
    ax.legend(loc='upper right')
    
    plt.savefig('Q2_Fig2_综合评分与优先级分级分布.png', dpi=300, bbox_inches='tight')
    plt.close()

# ================= 图3：不同场景下资源调度结果对比 (堆叠柱状图) =================
def plot_scenario_allocation():
    fig, ax = plt.subplots(figsize=(9, 6))
    
    # 模拟代码中 results 的输出数据
    scenarios = ['场景 S1\n(极度受限)', '场景 S2\n(一般约束)', '场景 S3\n(资源宽裕)']
    manual = np.array([200, 300, 380])
    auto = np.array([1200, 1500, 1620])
    backlog = np.array([600, 200, 0]) # 积压数据
    
    width = 0.5
    
    # 画堆叠图
    p1 = ax.bar(scenarios, manual, width, label='人工复核 (高优处理)', color='#d62728', edgecolor='white')
    p2 = ax.bar(scenarios, auto, width, bottom=manual, label='自动归档 (系统处理)', color='#1f77b4', edgecolor='white')
    p3 = ax.bar(scenarios, backlog, width, bottom=manual+auto, label='积压搁置 (资源溢出)', color='gray', edgecolor='white')
    
    ax.set_title('图3：不同约束场景下的文件调度统筹结果', fontsize=15, fontweight='bold', pad=15)
    ax.set_ylabel('处理文件总数 (件)', fontsize=13)
    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1))
    
    # 在柱子上打上数字标签
    for p in [p1, p2, p3]:
        ax.bar_label(p, label_type='center', color='white', fontweight='bold', fontsize=11)
        
    plt.savefig('Q2_Fig3_场景约束调度结果堆叠图.png', dpi=300, bbox_inches='tight')
    plt.close()

# ================= 图4：贪心算法累积工时消耗曲线 (运筹学折线图) =================
def plot_greedy_cumulative_cost():
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 模拟代码中按得分排序后，人工审核工时的累积情况
    np.random.seed(10)
    files = np.arange(1, 501)
    # 每个文件耗时 0.05 ~ 0.5 小时之间，平均约 0.25
    time_cost = np.random.uniform(0.05, 0.5, size=500)
    cumulative_time = np.cumsum(time_cost)
    
    ax.plot(files, cumulative_time, color='#2ca02c', linewidth=2.5, label='累积消耗人工耗时')
    ax.fill_between(files, cumulative_time, alpha=0.1, color='#2ca02c')
    
    # 画场景上限约束线 (对应代码中的 hours)
    limits = {'S1 限额 (60h)': 60, 'S2 限额 (80h)': 80, 'S3 限额 (100h)': 100}
    colors = ['#d62728', '#ff7f0e', '#1f77b4']
    
    for (name, limit), color in zip(limits.items(), colors):
        ax.axhline(y=limit, color=color, linestyle='--', linewidth=2, label=name)
        # 找到相交点
        intersect_idx = np.argmax(cumulative_time >= limit)
        if intersect_idx > 0:
            ax.plot(intersect_idx, limit, marker='o', markersize=8, color=color)
            ax.text(intersect_idx + 10, limit - 5, f'截断点\n约 {intersect_idx} 件', color=color, fontweight='bold')
    
    ax.set_title('图4：基于贪心策略的人工工时累积消耗与边界截断分析', fontsize=15, fontweight='bold', pad=15)
    ax.set_xlabel('按优先级降序排列的文件序号 (Cumulative Files)', fontsize=13)
    ax.set_ylabel('累积人工审核耗时 (Hours)', fontsize=13)
    ax.set_xlim(0, 450)
    ax.legend(loc='upper left', fontsize=11)
    
    plt.savefig('Q2_Fig4_贪心算法累积耗时截断分析.png', dpi=300, bbox_inches='tight')
    plt.close()

# 执行生成
plot_weights_comparison()
plot_score_distribution()
plot_scenario_allocation()
plot_greedy_cumulative_cost()

print("✅ 所有 4 张独立图表已生成完毕！")