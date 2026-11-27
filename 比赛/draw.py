import pandas as pd
import matplotlib.pyplot as plt

# ---------------------- 1. 修复读取数据的错误 ----------------------
# 错误写法：df = tokenized_docs.csv
# 正确写法：
df = pd.read_csv("tokenized_docs.csv")

# 去掉空内容
df = df[df['tokenized_content'].notna()]

# ---------------------- 2. 计算每篇词数 ----------------------
def count_words(text):
    return len(str(text).split())

df['word_count'] = df['tokenized_content'].apply(count_words)

# ---------------------- 3. 输出统计结果 ----------------------
mean_words = df['word_count'].mean()
max_words = df['word_count'].max()
min_words = df['word_count'].min()

print("="*50)
print(f"平均词数：{mean_words:.2f}")
print(f"最大词数：{max_words}")
print(f"最小词数：{min_words}")
print("="*50)

# ---------------------- 4. 绘制直方图 ----------------------
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文正常显示
plt.figure(figsize=(12,5))

plt.hist(df['word_count'], bins=30, color='#4A90E2', alpha=0.7, edgecolor='black')
plt.axvline(mean_words, color='red', linestyle='--', linewidth=2, label=f'平均词数：{mean_words:.1f}')

plt.title('文本长度分布直方图', fontsize=14)
plt.xlabel('词数', fontsize=12)
plt.ylabel('文件数量', fontsize=12)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()