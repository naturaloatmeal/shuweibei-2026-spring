import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import load_npz
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# === 路径 ===
out_dir = r"questionone\tfidf2"
npz_path = os.path.join(out_dir, "tfidf_matrix.npz")

# === 读取TF-IDF矩阵 ===
X = load_npz(npz_path)

# === 评估K范围 ===
k_min, k_max = 2, 15
ks = range(k_min, k_max + 1)

inertias = []
sil_scores = []

for k in ks:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(X, kmeans.labels_))

# === 绘图 ===
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(ks, inertias, marker="o")
plt.title("Elbow Method (Inertia)")
plt.xlabel("k")
plt.ylabel("Inertia")

plt.subplot(1, 2, 2)
plt.plot(ks, sil_scores, marker="o")
plt.title("Silhouette Score")
plt.xlabel("k")
plt.ylabel("Score")

plt.tight_layout()
plt.show()

# === 输出最佳k（轮廓系数最大） ===
best_k = ks[int(np.argmax(sil_scores))]
print("最佳k(轮廓系数最大):", best_k)