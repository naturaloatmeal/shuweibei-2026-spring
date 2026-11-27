import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.sparse import load_npz
import pandas as pd

# 加载稀疏矩阵
X_tfidf = load_npz('tfidf_matrix.npz')
print("稀疏矩阵形状:", X_tfidf.shape)

n_samples = X_tfidf.shape[0]
k_range = range(2, min(15, n_samples))

sse_list = []
sil_list = []

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_tfidf)
    sse_list.append(kmeans.inertia_)
    sil_list.append(silhouette_score(X_tfidf, labels))
    print(f"K={k} 完成, SSE={kmeans.inertia_:.2f}, Silhouette={sil_list[-1]:.4f}")

# 画图
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(k_range, sse_list, 'bo-')
axes[0].set_title('Elbow Method (SSE)')
axes[0].set_xlabel('K')
axes[0].set_ylabel('SSE')

axes[1].plot(k_range, sil_list, 'ro-')
axes[1].set_title('Silhouette Score')
axes[1].set_xlabel('K')
axes[1].set_ylabel('Score')
plt.tight_layout()
plt.show()

# 打印表格
df = pd.DataFrame({'K': list(k_range), 'SSE': sse_list, 'Silhouette': sil_list})
print(df)

best_k = k_range[np.argmax(sil_list)]
print(f"轮廓系数最大时建议的 K = {best_k}")