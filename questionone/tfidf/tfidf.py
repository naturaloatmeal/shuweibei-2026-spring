# -*- coding: utf-8 -*-
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import scipy.sparse as sp      # 用于保存稀疏矩阵
import joblib                   # 用于保存 TfidfVectorizer 对象
import os                       # 用于创建目录

# ==================== 配置区域（请根据你的文件修改） ====================
CSV_PATH = r"questionone\tokenized_docs.csv"   # 你的 CSV 文件路径
TEXT_COLUMN = "tokenized_content"            # 清洗后文本所在的列名
LABEL_COLUMN = "label"                       # 分类标签列名（没有标签就设为 None）
save_dir = r"questionone\tfidf"
# ======================================================================

# 1. 读取 CSV 文件
print("正在读取 CSV 文件...")
df = pd.read_csv(CSV_PATH)

# 检查列是否存在
if TEXT_COLUMN not in df.columns:
    raise ValueError(f"CSV 中找不到列 '{TEXT_COLUMN}'，可用列: {list(df.columns)}")

# 提取清洗好的文档列表（必须是字符串，词之间用空格分隔）
documents = df[TEXT_COLUMN].fillna('').astype(str).tolist()
print(f"共读取 {len(documents)} 条文档")

# 如果需要标签（用于分类），且列存在
labels = None
if LABEL_COLUMN and LABEL_COLUMN in df.columns:
    labels = df[LABEL_COLUMN].tolist()
    print(f"读取标签列 '{LABEL_COLUMN}'，类别数: {len(set(labels))}")

# 2. TF-IDF 向量化
print("\n正在计算 TF-IDF 特征...")
vectorizer = TfidfVectorizer(
    token_pattern=r"(?u)\b\w+\b",   # 匹配已分好的词（按空格切分即可）
    max_df=0.95,                     # 忽略出现在超过80%文档中的词（全局常见词）
    min_df=2,                       # 忽略出现在少于2个文档中的词（极稀疏词，可调）
    use_idf=True,
    smooth_idf=True,
    sublinear_tf=True               # 1+log(tf) 平滑
)

tfidf_matrix = vectorizer.fit_transform(documents)
print(f"TF-IDF 矩阵形状: {tfidf_matrix.shape}")
print(f"特征词总数: {len(vectorizer.get_feature_names_out())}")

# 3. 特征挖掘示例
feature_names = vectorizer.get_feature_names_out()

# ------------------- 3.1 提取每篇文档的关键词 -------------------
def extract_top_keywords(tfidf_vec, feature_names, doc_id, top_k=5):
    """返回第 doc_id 篇文档的 top_k 关键词及其 TF-IDF 值"""
    row = tfidf_vec[doc_id].toarray().flatten()
    non_zero = row.nonzero()[0]
    if len(non_zero) == 0:
        return []
    top_indices = non_zero[row[non_zero].argsort()[-top_k:][::-1]]
    return [(feature_names[i], round(row[i], 4)) for i in top_indices]

print("\n【示例】前3篇文档的关键词（top 3）：")
for i in range(min(10, len(documents))):
    keywords = extract_top_keywords(tfidf_matrix, feature_names, i, top_k=10)
    print(f"文档 {i+1}: {keywords}")

# ------------------- 3.2 文档相似度计算 -------------------
print("\n【示例】计算前5篇文档之间的余弦相似度矩阵：")
n_show = min(5, len(documents))
sub_matrix = tfidf_matrix[:n_show]
sim_matrix = cosine_similarity(sub_matrix)
sim_df = pd.DataFrame(sim_matrix,
                      index=[f"Doc{i+1}" for i in range(n_show)],
                      columns=[f"Doc{i+1}" for i in range(n_show)])
print(sim_df.round(3))

# ------------------- 3.3 找出与第一篇文章最相似的文档 -------------------
if len(documents) > 1:
    first_vec = tfidf_matrix[0]
    similarities = cosine_similarity(first_vec, tfidf_matrix).flatten()
    # 排除自身（索引0），取最相似的前3篇
    most_sim_indices = similarities.argsort()[-4:-1][::-1]  # 跳过自身
    print("\n与第一篇文章最相似的文档索引及相似度：")
    for idx in most_sim_indices:
        if idx != 0:
            print(f"  文档 {idx+1}: 相似度 {similarities[idx]:.4f}")

# ------------------- 3.4 全局最有区分性的词（IDF 最高）-------------------
idf_values = vectorizer.idf_
word_idf = dict(zip(feature_names, idf_values))
sorted_by_idf = sorted(word_idf.items(), key=lambda x: x[1], reverse=True)[:10]
print("\n全局最具区分性的词（只出现在少数文档中的词）：")
for word, idf in sorted_by_idf:
    print(f"  {word}: IDF={idf:.3f}")

# ------------------- 3.5 将 TF-IDF 特征用于机器学习模型 -------------------
# 3.5.1 聚类示例（KMeans）
print("\n【机器学习示例1】KMeans 聚类（假设分为3类）")
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(tfidf_matrix)

np.save(os.path.join(save_dir, "cluster_labels.npy"), cluster_labels)

print("前10篇文档的聚类结果：", cluster_labels[:10])

# 3.5.2 分类示例（如果有标签列，用随机森林演示）
if labels is not None:
    print("\n【机器学习示例2】使用 TF-IDF 特征训练分类器（随机森林）")
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
    
    X_train, X_test, y_train, y_test = train_test_split(
        tfidf_matrix, labels, test_size=0.2, random_state=42, stratify=labels
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print("分类报告：")
    print(classification_report(y_test, y_pred))
else:
    print("\n未提供标签列，跳过分类示例。")

# ==================== 保存 TF-IDF 特征矩阵及相关文件 ====================
print("\n正在保存 TF-IDF 特征数据...")
save_dir = "./tfidf_output"
os.makedirs(save_dir, exist_ok=True)

# 1. 保存稀疏 TF-IDF 矩阵（推荐，节省空间）
sp.save_npz(os.path.join(save_dir, "tfidf_matrix.npz"), tfidf_matrix)
print(f"已保存 TF-IDF 稀疏矩阵到 {save_dir}/tfidf_matrix.npz")

# 2. 保存特征词列表
pd.Series(feature_names).to_csv(os.path.join(save_dir, "feature_names.csv"),
                                index=False, header=False)
print(f"已保存特征词列表到 {save_dir}/feature_names.csv")

# 3. 保存 vectorizer 对象（用于后续对新文档做同样的 TF-IDF 转换）
joblib.dump(vectorizer, os.path.join(save_dir, "tfidf_vectorizer.pkl"))
print(f"已保存 TfidfVectorizer 对象到 {save_dir}/tfidf_vectorizer.pkl")

# 4. （可选）如果矩阵较小且你需要看全貌，可以保存为 CSV（稠密格式，慎用于大数据）
# 如果文档数 * 词数量 < 5_000_000（约500万）则保存，否则跳过
if tfidf_matrix.shape[0] * tfidf_matrix.shape[1] < 5000000:
    dense_df = pd.DataFrame(tfidf_matrix.toarray(), columns=feature_names)
    dense_df.to_csv(os.path.join(save_dir, "tfidf_dense.csv"), index=False)
    print(f"已保存稠密 CSV 矩阵到 {save_dir}/tfidf_dense.csv（注意文件可能很大）")
else:
    print("矩阵过大（超过500万个元素），跳过保存为稠密 CSV 格式。")

np.save('y_train.npy', labels)

print("\n所有任务完成！特征已成功保存到 'tfidf_output' 文件夹中。")