import os
import csv
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import load_npz
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics.pairwise import cosine_distances
from collections import Counter

# 增加 CSV 字段大小限制
csv.field_size_limit(100 * 1024 * 1024)

# ==================== 1. 加载问题一数据 ====================
print("加载问题一数据...")
vectorizer = joblib.load('tfidf_vectorizer.pkl')
X_train = load_npz('tfidf_matrix.npz')
y_train = np.load('cluster_labels.npy')
print(f"训练集形状: {X_train.shape}")
print(f"标签分布: {np.unique(y_train, return_counts=True)}")

# ==================== 2. 训练分类器 ====================
print("\n训练分类器...")
base_svm = SVC(kernel='linear', C=1.0, class_weight='balanced', probability=False)
clf = CalibratedClassifierCV(base_svm, method='sigmoid', cv=5)
clf.fit(X_train, y_train)
joblib.dump(clf, 'classifier_for_q2.pkl')
print("分类器已保存")

# ==================== 3. 加载数据集2（多个CSV） ====================
print("\n加载数据集2...")
data2_folder = r"questiontwo\csv2"   # 请修改为实际路径
csv_files = [f for f in os.listdir(data2_folder) if f.endswith('.csv')]
df_list = [pd.read_csv(os.path.join(data2_folder, f)) for f in csv_files]
df_ds2 = pd.concat(df_list, ignore_index=True)
print(f"数据集2样本数: {len(df_ds2)}")

# 文本列拼接（根据你的实际列名：title, content_snippet）
def combine_text(row):
    title = str(row.get('title', ''))
    snippet = str(row.get('content_snippet', ''))
    return title + "。" + snippet

ds2_texts = df_ds2.apply(combine_text, axis=1).tolist()
X_ds2 = vectorizer.transform(ds2_texts)

# ==================== 4. 加载数据集3（单个CSV） ====================
print("\n加载数据集3...")
ds3_csv_path = r"questiontwo\csv3\数据集3：后续流入的匿名原始文件数据.csv"
df_ds3 = pd.read_csv(ds3_csv_path, engine='python')
print(f"数据集3样本数: {len(df_ds3)}")

# 提取文本列（根据实际列名，可能是 'content' 或第一列）
if 'content' in df_ds3.columns:
    ds3_texts = df_ds3['content'].fillna('').astype(str).tolist()
else:
    ds3_texts = df_ds3.iloc[:, 0].fillna('').astype(str).tolist()
X_ds3 = vectorizer.transform(ds3_texts)

# ==================== 5. 预测 ====================
print("\n开始预测...")
y_ds2_pred = clf.predict(X_ds2)
y_ds2_proba = clf.predict_proba(X_ds2)
conf_ds2 = np.max(y_ds2_proba, axis=1)

y_ds3_pred = clf.predict(X_ds3)
y_ds3_proba = clf.predict_proba(X_ds3)
conf_ds3 = np.max(y_ds3_proba, axis=1)

# 保存初步结果
ds2_out = pd.DataFrame({
    'doc_id': range(len(df_ds2)),
    'pred_class': y_ds2_pred,
    'confidence': conf_ds2
})
ds3_out = pd.DataFrame({
    'file_name': df_ds3.get('original_filename', range(len(df_ds3))),
    'pred_class': y_ds3_pred,
    'confidence': conf_ds3
})
ds2_out.to_csv('result_dataset2.csv', index=False)
ds3_out.to_csv('result_dataset3.csv', index=False)
print("初步预测结果已保存")

# ==================== 6. 评价指标 ====================
print("\n计算评价指标...")
avg_conf = (conf_ds2.mean() + conf_ds3.mean()) / 2
print(f"平均置信度（合理性）: {avg_conf:.4f}")

def feature_drift(X_src, X_tgt):
    mu_src = X_src.mean(axis=0).A.flatten()
    mu_tgt = X_tgt.mean(axis=0).A.flatten()
    return cosine_distances([mu_src], [mu_tgt])[0][0]

drift2 = feature_drift(X_train, X_ds2)
drift3 = feature_drift(X_train, X_ds3)
avg_drift = (drift2 + drift3) / 2
print(f"特征空间平均漂移（越小迁移适用性越好）: {avg_drift:.4f}")

# 可解释性：主题关键词匹配率（请替换为真实的LDA主题词）
topic_keywords = {
    0: ['财务', '预算', '支出', '报销', '审计'],
    1: ['合同', '甲方', '乙方', '违约', '条款'],
    2: ['技术', '研发', '专利', '算法', '系统']
}

def keyword_match_rate(texts, labels, top_k=5):
    total, cnt = 0, 0
    for text, lab in zip(texts, labels):
        if not isinstance(text, str) or len(text.strip()) == 0:
            continue
        words = text.split()
        if not words:
            continue
        top_words = [w for w, _ in Counter(words).most_common(top_k)]
        kw_set = set(topic_keywords.get(lab, []))
        if kw_set:
            overlap = len(set(top_words) & kw_set)
            total += overlap / min(top_k, len(kw_set))
            cnt += 1
    return total / cnt if cnt else 0

# 合并文本和标签
all_texts = ds2_texts + ds3_texts
all_labels = list(y_ds2_pred) + list(y_ds3_pred)
match_rate = keyword_match_rate(all_texts, all_labels)
print(f"主题关键词匹配率（可解释性）: {match_rate:.4f}")

metrics_df = pd.DataFrame({
    '指标': ['平均置信度', '特征空间漂移', '主题关键词匹配率'],
    '数值': [avg_conf, avg_drift, match_rate]
})
metrics_df.to_csv('evaluation_metrics.csv', index=False)
print("评价指标已保存")

# ==================== 7. 模糊样本识别 ====================
print("\n模糊样本识别...")
theta_low, theta_diff = 0.5, 0.1

def classify_ambiguity(proba_vec):
    sorted_idx = np.argsort(proba_vec)[::-1]
    p1 = proba_vec[sorted_idx[0]]
    p2 = proba_vec[sorted_idx[1]] if len(sorted_idx) > 1 else 0
    if p1 < theta_low:
        return "无法明确归类", []
    elif (p1 - p2) < theta_diff:
        return "多类特征（模糊）", sorted_idx[:3].tolist()
    else:
        return "明确归类", [sorted_idx[0]]

# 数据集2
ambiguity2 = [classify_ambiguity(p)[0] for p in y_ds2_proba]
candidates2 = [classify_ambiguity(p)[1] for p in y_ds2_proba]
ds2_out['ambiguity_type'] = ambiguity2
ds2_out['candidate_classes'] = candidates2

# 数据集3
ambiguity3 = [classify_ambiguity(p)[0] for p in y_ds3_proba]
candidates3 = [classify_ambiguity(p)[1] for p in y_ds3_proba]
ds3_out['ambiguity_type'] = ambiguity3
ds3_out['candidate_classes'] = candidates3

ds2_out.to_csv('result_dataset2_with_ambiguity.csv', index=False)
ds3_out.to_csv('result_dataset3_with_ambiguity.csv', index=False)

ratio2 = (np.array(ambiguity2) != '明确归类').mean()
ratio3 = (np.array(ambiguity3) != '明确归类').mean()
print(f"数据集2 模糊/无法归类比例: {ratio2:.2%}")
print(f"数据集3 模糊/无法归类比例: {ratio3:.2%}")

print("\n所有任务完成！结果文件已生成。")