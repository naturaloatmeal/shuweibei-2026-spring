import csv
import joblib
import os
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

csv.field_size_limit(100 * 1024 * 1024)

# 1. 加载 TF‑IDF 向量化器（新数据做同样变换时需要）—— 必须用 joblib
vectorizer = joblib.load('tfidf_vectorizer.pkl')
print("加载成功，类型：", type(vectorizer))

# 2. 加载数据集1的 TF‑IDF 特征矩阵（稀疏矩阵）
X_train = load_npz('tfidf_matrix.npz')   # 形状 (n_samples, n_features)

# 3. 加载聚类标签
y_train = np.load('cluster_labels.npy')    # 或者 pd.read_csv(...)

print("训练集形状:", X_train.shape)
print("标签分布:", np.unique(y_train, return_counts=True))
# 4. 训练 SVM 分类器（带概率校准）
print("\n训练分类器...")

# 使用线性 SVM，并开启类别平衡
base_svm = SVC(kernel='linear', C=1.0, class_weight='balanced', probability=False)

# 概率校准（使 predict_proba 可用）
clf = CalibratedClassifierCV(base_svm, method='sigmoid', cv=5)
clf.fit(X_train, y_train)

print("训练完成")

# 5. 保存分类器（方便以后使用）
joblib.dump(clf, 'classifier_for_q2.pkl')
print("分类器已保存为 classifier_for_q2.pkl")

# ========== 加载数据集2 ==========
print("\n加载数据集2...")

data2_folder = r"questiontwo\csv2"

# 获取文件夹下所有 .csv 文件
csv_files = [f for f in os.listdir(data2_folder) if f.endswith('.csv')]

if not csv_files:
    raise FileNotFoundError(f"文件夹 {data2_folder} 中没有 CSV 文件")

print(f"找到 {len(csv_files)} 个 CSV 文件")

# 逐个读取并合并
df_list = []
for file in csv_files:
    file_path = os.path.join(data2_folder, file)
    df_temp = pd.read_csv(file_path)
    df_list.append(df_temp)

df_ds2 = pd.concat(df_list, ignore_index=True)
print(f"合并后的数据集2形状: {df_ds2.shape}")
print("列名:", df_ds2.columns.tolist()) 

# 拼接标题和正文片段作为文本
def combine_text(row):
    title = str(row.get('title', ''))
    snippet = str(row.get('content_snippet', ''))
    return title + "。" + snippet

ds2_texts = df_ds2.apply(combine_text, axis=1).tolist()

# 使用已经训练好的 vectorizer 进行 TF-IDF 转换
X_ds2 = vectorizer.transform(ds2_texts)
print(f"数据集2 样本数: {X_ds2.shape[0]}，特征维度: {X_ds2.shape[1]}")

import os
# 如果你还没有文档解析库，需要安装：pip install PyPDF2 python-docx textract

def extract_text_from_file(file_path):
    """根据文件扩展名提取文本（简化版，可根据需要扩展）"""
    ext = os.path.splitext(file_path)[1].lower()
    text = ""
    try:
        if ext == '.pdf':
            import PyPDF2
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text += page.extract_text() or ""
        elif ext in ['.docx', '.doc']:
            import docx
            doc = docx.Document(file_path)
            text = "\n".join([p.text for p in doc.paragraphs])
        elif ext == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            # 其他格式尝试用 textract
            import textract
            text = textract.process(file_path).decode('utf-8')
    except Exception as e:
        print(f"提取失败 {file_path}: {e}")
        text = ""
    return text

# 获取文件夹下所有文件
ds3_folder = "questiontwo\\csv3"
ds3_files = [os.path.join(ds3_folder, f) for f in os.listdir(ds3_folder) if os.path.isfile(os.path.join(ds3_folder, f))]
ds3_texts = []
ds3_ids = []
for fpath in ds3_files:
    text = extract_text_from_file(fpath)
    ds3_texts.append(text)
    ds3_ids.append(os.path.basename(fpath))

# 转换为 TF‑IDF 特征
X_ds3 = vectorizer.transform(ds3_texts)
print(f"数据集3 样本数: {X_ds3.shape[0]}，特征维度: {X_ds3.shape[1]}")

# ========== 预测 ==========
print("\n开始预测...")

# 数据集2预测
y_ds2_pred = clf.predict(X_ds2)
y_ds2_proba = clf.predict_proba(X_ds2)
conf_ds2 = np.max(y_ds2_proba, axis=1)

# 数据集3预测
y_ds3_pred = clf.predict(X_ds3)
y_ds3_proba = clf.predict_proba(X_ds3)
conf_ds3 = np.max(y_ds3_proba, axis=1)

# 保存初步预测结果（不含模糊标记）
ds2_out = pd.DataFrame({
    'doc_id': range(len(df_ds2)),  # 如果你有原始ID列，可以用 df_ds2['original_filename'] 等
    'pred_class': y_ds2_pred,
    'confidence': conf_ds2
})
ds3_out = pd.DataFrame({
    'file_name': df_ds3['original_filename'] if 'original_filename' in df_ds3.columns else range(len(df_ds3)),
    'pred_class': y_ds3_pred,
    'confidence': conf_ds3
})

ds2_out.to_csv('result_dataset2.csv', index=False)
ds3_out.to_csv('result_dataset3.csv', index=False)
print("初步预测结果已保存")

# ========== 评价指标 ==========
from sklearn.metrics.pairwise import cosine_distances
from collections import Counter

# 2.1 合理性：平均置信度
avg_conf = (np.mean(conf_ds2) + np.mean(conf_ds3)) / 2
print(f"\n平均置信度（合理性）: {avg_conf:.4f}")

# 2.2 迁移适用性：特征空间漂移（余弦距离）
def feature_drift(X_source, X_target):
    mu_src = X_source.mean(axis=0).A.flatten()
    mu_tgt = X_target.mean(axis=0).A.flatten()
    return cosine_distances([mu_src], [mu_tgt])[0][0]

drift_ds2 = feature_drift(X_train, X_ds2)
drift_ds3 = feature_drift(X_train, X_ds3)
avg_drift = (drift_ds2 + drift_ds3) / 2
print(f"特征空间平均漂移（越小迁移适用性越好）: {avg_drift:.4f}")

# 2.3 可解释性：主题关键词匹配率
# ！！！重要：你需要从问题一的LDA中提取每个类别的真实关键词，这里用示例占位！！！
topic_keywords = {
    0: ['财务', '预算', '支出', '报销', '审计'],   # 示例，请替换为真实LDA主题词
    1: ['合同', '甲方', '乙方', '违约', '条款'],
    2: ['技术', '研发', '专利', '算法', '系统']
}

def keyword_match_rate(texts, pred_labels, top_k=5):
    total_ratio = 0
    count = 0
    for text, label in zip(texts, pred_labels):
        if not isinstance(text, str) or len(text.strip()) == 0:
            continue
        words = text.split()
        if len(words) == 0:
            continue
        top_words = [w for w, _ in Counter(words).most_common(top_k)]
        kw_set = set(topic_keywords.get(label, []))
        if kw_set:
            overlap = len(set(top_words) & kw_set)
            ratio = overlap / min(top_k, len(kw_set))
            total_ratio += ratio
            count += 1
    return total_ratio / count if count > 0 else 0

# 数据集2的文本内容（用于计算）
ds2_texts_for_eval = df_ds2['content'].fillna('').astype(str).tolist()
# 数据集3的文本内容（假设CSV中有一列比如'content'或'text'，请根据实际列名修改）
# 你的数据集3只有1行，需要提取文本列
if 'content' in df_ds3.columns:
    ds3_texts_for_eval = df_ds3['content'].fillna('').astype(str).tolist()
elif 'text' in df_ds3.columns:
    ds3_texts_for_eval = df_ds3['text'].fillna('').astype(str).tolist()
else:
    # 如果都没有，尝试第一列
    ds3_texts_for_eval = df_ds3.iloc[:, 0].fillna('').astype(str).tolist()

all_texts = ds2_texts_for_eval + ds3_texts_for_eval
all_preds = list(y_ds2_pred) + list(y_ds3_pred)
match_rate = keyword_match_rate(all_texts, all_preds)
print(f"主题关键词匹配率（可解释性）: {match_rate:.4f}")

# 保存评价指标表
metrics_df = pd.DataFrame({
    '指标': ['平均置信度', '特征空间漂移', '主题关键词匹配率'],
    '数值': [avg_conf, avg_drift, match_rate]
})
metrics_df.to_csv('evaluation_metrics.csv', index=False)
print("评价指标已保存至 evaluation_metrics.csv")

# ========== 模糊样本识别 ==========
theta_low = 0.5      # 置信度低于此值 → 无法明确归类
theta_diff = 0.1     # 最大概率与次大概率差小于此值 → 多类特征（模糊）

def classify_ambiguity(proba_vec):
    sorted_idx = np.argsort(proba_vec)[::-1]
    p1 = proba_vec[sorted_idx[0]]
    p2 = proba_vec[sorted_idx[1]] if len(sorted_idx) > 1 else 0
    if p1 < theta_low:
        return "无法明确归类", []
    elif (p1 - p2) < theta_diff:
        top_n = 3
        candidates = sorted_idx[:top_n].tolist()
        return "多类特征（模糊）", candidates
    else:
        return "明确归类", [sorted_idx[0]]

# 处理数据集2
ambiguity2 = []
candidates2 = []
for proba in y_ds2_proba:
    typ, cand = classify_ambiguity(proba)
    ambiguity2.append(typ)
    candidates2.append(cand)
ds2_out['ambiguity_type'] = ambiguity2
ds2_out['candidate_classes'] = candidates2

# 处理数据集3
ambiguity3 = []
candidates3 = []
for proba in y_ds3_proba:
    typ, cand = classify_ambiguity(proba)
    ambiguity3.append(typ)
    candidates3.append(cand)
ds3_out['ambiguity_type'] = ambiguity3
ds3_out['candidate_classes'] = candidates3

# 保存带模糊标记的结果
ds2_out.to_csv('result_dataset2_with_ambiguity.csv', index=False)
ds3_out.to_csv('result_dataset3_with_ambiguity.csv', index=False)

# 统计比例
ratio2 = (np.array(ambiguity2) != '明确归类').mean()
ratio3 = (np.array(ambiguity3) != '明确归类').mean()
print(f"\n数据集2 模糊/无法归类比例: {ratio2:.2%}")
print(f"数据集3 模糊/无法归类比例: {ratio3:.2%}")
print("\n所有结果已保存完成！")