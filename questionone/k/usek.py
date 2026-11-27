import os
import pandas as pd
import numpy as np
import pickle
from scipy.sparse import load_npz
from sklearn.cluster import KMeans

# ================== 配置 ==================
DATA_FOLDER = r"questionone\csv1"   # 请改成你的真实路径
NPZ_FILE = "tfidf_matrix.npz"          # 已经保存好的稀疏矩阵文件
FEATURE_CSV = "feature_names.csv"      # 特征词列表 CSV
K = 6                                  # 你最终选定的聚类数（可改）
# =========================================

# ------------------ 1. 获取文件名列表（顺序与矩阵行完全一致）-----------------
print("正在从文件夹读取文件名...")
# 注意：必须按照与生成 tfidf_matrix.npz 时完全相同的顺序读取文件
# 最简单的方法是按文件名排序（假设你当初也是用 sorted(os.listdir())）
filenames = []
for fname in sorted(os.listdir(DATA_FOLDER)):
    full_path = os.path.join(DATA_FOLDER, fname)
    if os.path.isfile(full_path):
        filenames.append(fname)
print(f"找到 {len(filenames)} 个文件，应与矩阵行数一致")

# ------------------ 2. 加载稀疏矩阵 ------------------
print("加载 TF-IDF 矩阵...")
X_tfidf = load_npz(NPZ_FILE)
print(f"矩阵形状: {X_tfidf.shape}")

# 检查数量是否匹配
if X_tfidf.shape[0] != len(filenames):
    raise ValueError(f"矩阵行数 {X_tfidf.shape[0]} 与文件数 {len(filenames)} 不匹配！"
                     "\n请确认 DATA_FOLDER 与生成矩阵时的文件夹完全相同，且排序方式一致。")

# ------------------ 3. 聚类 ------------------
print(f"正在聚类 K={K} ...")
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
kmeans.fit(X_tfidf)
labels = kmeans.labels_   # 每个样本的标签

# ------------------ 4. 保存分类结果（文件名 + 簇标签）-----------------
df_result = pd.DataFrame({"filename": filenames, "cluster_id": labels})
df_result.to_csv("classification_result.csv", index=False, encoding="utf-8-sig")
print("已保存分类结果：classification_result.csv")

# ------------------ 5. 保存聚类模型（用于第二问）-----------------
with open("kmeans_model.pkl", "wb") as f:
    pickle.dump(kmeans, f)
print("已保存聚类模型：kmeans_model.pkl")

# ------------------ 6. 保存每个簇的关键词（便于论文展示）-----------------
print("加载特征词列表...")
feature_names = pd.read_csv(FEATURE_CSV).iloc[:, 0].tolist()

# 取每个簇中心权重最高的15个词
cluster_keywords = {}
for i in range(K):
    center = kmeans.cluster_centers_[i]
    top_indices = center.argsort()[-15:][::-1]
    top_words = [feature_names[idx] for idx in top_indices]
    cluster_keywords[f"簇_{i}"] = top_words

# 转换为DataFrame并保存
df_keywords = pd.DataFrame(dict([(k, pd.Series(v)) for k, v in cluster_keywords.items()]))
df_keywords.to_csv("cluster_keywords.csv", index=False, encoding="utf-8-sig")
print("已保存每个簇的关键词：cluster_keywords.csv")

# ------------------ 7. （可选）输出各簇文件数量统计 ------------------
print("\n各簇文件数量统计：")
print(pd.Series(labels).value_counts().sort_index())