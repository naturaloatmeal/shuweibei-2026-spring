import pandas as pd
# 读取之前保存的分类结果
df_result = pd.read_csv('classification_result.csv')

# 建立映射（请根据你的实际归纳结果修改）
topic_map = {
    0: '地区旅游类',
    1: '地区收入类',
    2: '地区情况类',
    3: '企业投资类',
    4: '数据分布类',
    5: '技术指标类'
}

df_result['topic'] = df_result['cluster_id'].map(topic_map)
df_result.to_csv('final_classification.csv', index=False, encoding='utf-8-sig')
print("已保存 final_classification.csv，前三行预览：")
print(df_result.head())