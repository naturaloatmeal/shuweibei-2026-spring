import os
import glob
import numpy as np
import pandas as pd
import warnings
from collections import defaultdict
import jieba.posseg as pseg
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import silhouette_score
from scipy.stats import entropy
from scipy.linalg import sqrtm
from sklearn.decomposition import PCA
import docx
from PIL import Image
import pytesseract
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import torch 
import re

warnings.filterwarnings('ignore')

# ==================== 0. 基础配置与安全分词 ====================
def load_stopwords(filepath="stopwords.txt"):
    stopwords = set()
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip(): stopwords.add(line.strip())
    else:
        basic = ["公司","企业","项目","工作","人员","管理","规定","要求","相关","文件","附件","时间","情况","内容","问题","关于","系统","单位","部分","部门","领导"]
        stopwords = set(basic)
    return stopwords

STOPWORDS = load_stopwords("stopwords.txt")

def clean_and_cut(text):
    text = re.sub(r'[^\u4e00-\u9fa5]+', ' ', str(text))
    words = pseg.lcut(text)
    valid_words = []
    for word, flag in words:
        if len(word) > 1 and flag.startswith('n') and word not in STOPWORDS:
            valid_words.append(word)
    return " ".join(valid_words)

def parallel_tokenize(texts, desc="特征清洗提取"):
    """安全稳定的文本清洗与分词，避免 Windows 多进程词典锁死问题"""
    print(f"\n  -> 开始安全分词解析: {desc}...")
    results = []
    for text in tqdm(texts, total=len(texts), desc=desc):
        try:
            results.append(clean_and_cut(str(text)))
        except Exception:
            results.append("")
    return results

def cosine_similarity_gpu(X_dense, C_dense):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        X_tensor = torch.tensor(X_dense, dtype=torch.float32, device=device)
        C_tensor = torch.tensor(C_dense, dtype=torch.float32, device=device)
        X_norm = torch.nn.functional.normalize(X_tensor, p=2, dim=1)
        C_norm = torch.nn.functional.normalize(C_tensor, p=2, dim=1)
        sim_matrix = torch.mm(X_norm, C_norm.transpose(0, 1))
        return sim_matrix.cpu().numpy()
    else:
        return cosine_similarity(X_dense, C_dense)

# ==================== 1. 构建问题1分类体系 (提取Top词用于可解释性) ====================
def build_model_from_q1_data(csv_path='pipeline_clustered_dataset.csv'):
    print(f"正在读取第一问聚类结果并构建分类体系: {csv_path}")
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['content', 'cluster_label'])
    
    corpus_q1 = df['content'].tolist()
    labels_q1 = df['cluster_label'].tolist()
    
    tokenized_corpus = parallel_tokenize(corpus_q1, desc="Q1历史数据处理")
    
    vectorizer = TfidfVectorizer(max_features=2500)
    X_q1 = vectorizer.fit_transform(tokenized_corpus)
    X_q1_dense = X_q1.toarray()

    class_centers = {}
    class_topwords = {} # 保存各类别关键词用于可解释性评价
    feature_names = vectorizer.get_feature_names_out()
    unique_labels = list(dict.fromkeys(labels_q1))

    for lab in unique_labels:
        idx = [i for i, l in enumerate(labels_q1) if l == lab]
        center_vec = np.array(X_q1_dense[idx].mean(axis=0)).flatten()
        class_centers[lab] = center_vec
        
        # 提取 Top-15 核心词
        top_indices = center_vec.argsort()[-15:][::-1]
        class_topwords[lab] = [feature_names[i] for i in top_indices]

    return vectorizer, class_centers, unique_labels, class_topwords, X_q1_dense

# ==================== 2. 文件提取 ====================
def extract_text_from_single_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)
    text = ""
    try:
        if ext in ['.doc', '.docx']:
            doc = docx.Document(file_path)
            text = "\n".join([para.text for para in doc.paragraphs])
        elif ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            text = pytesseract.image_to_string(Image.open(file_path), lang='chi_sim')
        elif ext in ['.txt']:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
        elif ext in ['.csv']:
            for enc in ['utf-8', 'gbk', 'gb2312']:
                try:
                    df = pd.read_csv(file_path, encoding=enc)
                    parts = []
                    for _, row in df.iterrows():
                        parts.extend([str(val).strip() for val in row if pd.notna(val)])
                    text = ' '.join(parts)
                    break
                except Exception: continue
        elif ext in ['.xls', '.xlsx']:
            df = pd.read_excel(file_path)
            parts = []
            for _, row in df.iterrows():
                parts.extend([str(val).strip() for val in row if pd.notna(val)])
            text = ' '.join(parts)
    except Exception:
        pass 
    return filename, file_path, text.strip()

def build_or_load_dataset_csv(folder_path, output_csv_name):
    if os.path.exists(output_csv_name):
        print(f"  -> 发现已缓存文件 {output_csv_name}，直接加载。")
        df = pd.read_csv(output_csv_name)
        df = df.dropna(subset=['content']).reset_index(drop=True)
        return df

    all_files = [os.path.join(r, f) for r, d, files in os.walk(folder_path) for f in files]
    if not all_files: return pd.DataFrame()

    print(f"  -> 开始扫描 {folder_path} 中的 {len(all_files)} 个文件进行提取...")
    data = []
    with ThreadPoolExecutor(max_workers=min(32, os.cpu_count() * 2)) as executor:
        future_to_file = {executor.submit(extract_text_from_single_file, path): path for path in all_files}
        for future in tqdm(as_completed(future_to_file), total=len(all_files), desc=f"解析转化 {output_csv_name}"):
            filename, filepath, text = future.result()
            if text:
                data.append({'filename': filename, 'filepath': filepath, 'content': text})
    
    df = pd.DataFrame(data)
    df.to_csv(output_csv_name, index=False, encoding='utf-8-sig')
    return df

# ==================== 3. 核心分类 ====================
def classify_documents(df, vectorizer, class_centers, desc_name):
    if df.empty: return [], [], [], []
    
    tokenized_texts = parallel_tokenize(df['content'].tolist(), desc=f"{desc_name} 特征清洗")
    
    X_new = vectorizer.transform(tokenized_texts)
    X_new_dense = X_new.toarray()

    class_labels = list(class_centers.keys())
    center_matrix = np.array([class_centers[lab] for lab in class_labels])

    sim_matrix = cosine_similarity_gpu(X_new_dense, center_matrix)
    
    scale_factor = 20.0  
    scaled_sim = sim_matrix * scale_factor
    prob_vectors = np.exp(scaled_sim) / np.sum(np.exp(scaled_sim), axis=1, keepdims=True)

    pred_indices = np.argmax(prob_vectors, axis=1)
    pred_labels = [class_labels[i] for i in pred_indices]

    # 返回 tokenized_texts 和 X_new_dense 以供高级指标计算
    return pred_labels, prob_vectors, tokenized_texts, X_new_dense

# ==================== 4. 评价与模糊判定 (全面包含六大指标) ====================
def apply_fuzzy_mechanism_and_evaluate(prob_vectors, class_labels, pred_labels, tokenized_texts, X_new_dense, class_topwords, X_q1_dense, dataset_name):
    total_samples = prob_vectors.shape[0]
    if total_samples == 0: return [], [], [], [], {}

    flags, recommended_categories, fuzzy_labels, max_probs = [], [], [], []
    
    prob_thresh = 0.15     
    entropy_thresh = 0.8   
    margin_thresh = 0.10   
    
    # 模糊判定过程
    for i in range(total_samples):
        probs = prob_vectors[i]
        max_prob = np.max(probs)
        max_probs.append(max_prob)
        
        top2 = np.sort(probs)[-2:]
        margin = top2[1] - top2[0] if len(top2) > 1 else 1.0
        
        ent = entropy(probs, base=2)
        max_ent = np.log2(len(probs))
        norm_ent = ent / max_ent if max_ent > 0 else 0

        if max_prob < prob_thresh:
            flags.append("无法归类(Unclassifiable)")
            fuzzy_labels.append("离群/未知数据(需清洗)")
            top_indices = np.argsort(probs)[-3:][::-1]
            recommended_categories.append([class_labels[j] for j in top_indices])
        elif norm_ent > entropy_thresh and margin < margin_thresh:
            flags.append("多类别特征(Multi-topic)")
            cats = [class_labels[j] for j, p in enumerate(probs) if p > 0.1]
            recommended_categories.append(cats[:3]) 
            fuzzy_labels.append("交叉融合: " + "-".join(cats[:3]))
        else:
            flags.append("明确归类(Confident)")
            top_idx = np.argmax(probs)
            recommended_categories.append([class_labels[top_idx]])
            fuzzy_labels.append(class_labels[top_idx])

    # ---- 计算基础指标 ----
    unclassifiable_count = sum(1 for f in flags if '无法归类' in f)
    multi_count = sum(1 for f in flags if '多类别' in f)
    confident_count = total_samples - unclassifiable_count - multi_count
    
    avg_confidence = np.mean(max_probs)
    coverage_rate = 1.0 - (unclassifiable_count / total_samples) if total_samples > 0 else 0

    # ---- 新增指标1：轮廓系数 (Silhouette Score) ----
    if len(set(pred_labels)) > 1:
        sil_score = silhouette_score(X_new_dense, pred_labels, metric='cosine')
    else:
        sil_score = 0.0

    # ---- 新增指标2：模型可解释性 (Interpretability - Jaccard Index) ----
    # 判断新文本中是否包含了所属类别的核心特征词
    interpret_scores = []
    for i, lab in enumerate(pred_labels):
        text_words = set(tokenized_texts[i].split())
        top_words = set(class_topwords[lab])
        intersection = text_words.intersection(top_words)
        union = text_words.union(top_words)
        jaccard = len(intersection) / len(union) if union else 0
        interpret_scores.append(jaccard)
    avg_interpretability = np.mean(interpret_scores)

    # ---- 新增指标3：迁移适用性 (Frechet Distance / Data Shift) ----
    # 对比 Q1 老数据分布 和 当前新数据分布 的差异，距离越小说明迁移性越好
    try:
        pca = PCA(n_components=min(50, X_q1_dense.shape[1], X_new_dense.shape[1], X_q1_dense.shape[0], X_new_dense.shape[0]))
        X_q1_pca = pca.fit_transform(X_q1_dense)
        X_new_pca = pca.transform(X_new_dense)

        mu1, sigma1 = np.mean(X_q1_pca, axis=0), np.cov(X_q1_pca, rowvar=False)
        mu2, sigma2 = np.mean(X_new_pca, axis=0), np.cov(X_new_pca, rowvar=False)

        diff = mu1 - mu2
        covmean, _ = sqrtm(sigma1.dot(sigma2), disp=False)
        if np.iscomplexobj(covmean):
            covmean = covmean.real

        frechet_dist = max(0, np.sum(diff**2) + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    except Exception:
        frechet_dist = np.nan

    metrics = {
        '所属数据集': dataset_name,
        '总样本数 (Total Samples)': total_samples,
        '分类覆盖率 (Coverage)': f"{coverage_rate*100:.2f}%",
        '平均置信度 (Confidence)': f"{avg_confidence:.4f}",
        '轮廓系数 (Silhouette Score)': f"{sil_score:.4f}",
        '可解释性 (Interpretability Jaccard)': f"{avg_interpretability:.4f}",
        '迁移适用性 (Frechet Distance)': f"{frechet_dist:.4f}" if not np.isnan(frechet_dist) else "N/A",
        '明确归类数量 (Confident)': confident_count,
        '交叉融合数量 (Multi-topic)': multi_count,
        '无法归类数量 (Unclassifiable)': unclassifiable_count
    }

    return flags, recommended_categories, fuzzy_labels, max_probs, metrics

# ==================== 主流程 ====================
if __name__ == "__main__":
    Q1_MODEL_PATH = 'pipeline_clustered_dataset.csv' 
    DATASET2_PATH = r'questiontwo\csv2'
    DATASET3_PATH = r'questiontwo\csv3'
    
    CSV_DS2_CACHE = '已解析_数据集2.csv'
    CSV_DS3_CACHE = '已解析_数据集3.csv'

    print("=== [步骤1] 构建带有特征解释能力的分类体系 ===")
    if not os.path.exists(Q1_MODEL_PATH):
        print(f"错误: 找不到 {Q1_MODEL_PATH}")
        exit()
    vectorizer, class_centers, class_labels, class_topwords, X_q1_dense = build_model_from_q1_data(Q1_MODEL_PATH)
    
    print("\n=== [步骤2] 独立加载与转换新数据 ===")
    print("【处理数据集 2】")
    df_ds2 = build_or_load_dataset_csv(DATASET2_PATH, CSV_DS2_CACHE)
    print("\n【处理数据集 3】")
    df_ds3 = build_or_load_dataset_csv(DATASET3_PATH, CSV_DS3_CACHE)

    print("\n=== [步骤3 & 4] 高级评估计算 (包含迁移适用性等新指标) ===")
    metrics_list = []
    
    if not df_ds2.empty:
        print("\n>>> 开始评估 [数据集 2] <<<")
        pred2, prob2, tok2, X_ds2 = classify_documents(df_ds2, vectorizer, class_centers, "数据集2")
        flags2, rec_cats2, fuzzy2, maxp2, met2 = apply_fuzzy_mechanism_and_evaluate(
            prob2, class_labels, pred2, tok2, X_ds2, class_topwords, X_q1_dense, "数据集2"
        )
        metrics_list.append(met2)
        
        df_ds2['硬干预分类标签'] = pred2
        df_ds2['最大置信度'] = [f"{p:.4f}" for p in maxp2]
        df_ds2['数据状态诊断'] = flags2
        df_ds2['建议关联类别'] = [", ".join(cats) for cats in rec_cats2]
        df_ds2['模糊处理后最终标签'] = fuzzy2

    if not df_ds3.empty:
        print("\n>>> 开始评估 [数据集 3] <<<")
        pred3, prob3, tok3, X_ds3 = classify_documents(df_ds3, vectorizer, class_centers, "数据集3")
        flags3, rec_cats3, fuzzy3, maxp3, met3 = apply_fuzzy_mechanism_and_evaluate(
            prob3, class_labels, pred3, tok3, X_ds3, class_topwords, X_q1_dense, "数据集3"
        )
        metrics_list.append(met3)
        
        df_ds3['硬干预分类标签'] = pred3
        df_ds3['最大置信度'] = [f"{p:.4f}" for p in maxp3]
        df_ds3['数据状态诊断'] = flags3
        df_ds3['建议关联类别'] = [", ".join(cats) for cats in rec_cats3]
        df_ds3['模糊处理后最终标签'] = fuzzy3

    # ==================== 结果分开显示与保存 ====================
    print("\n" + "="*50)
    print("      问题2：各数据集【六维量化评价】独立报告")
    print("="*50)
    for met in metrics_list:
        print(f"【{met['所属数据集']} 综合表现】")
        for k, v in met.items():
            if k != '所属数据集':
                print(f"  ▶ {k}: {v}")
        print("-" * 40)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    if not df_ds2.empty:
        save_path_ds2 = os.path.join(script_dir, 'Q2_数据集2_分类明细与模糊处理表.csv')
        df_ds2.to_csv(save_path_ds2, index=False, encoding='utf-8-sig')

    if not df_ds3.empty:
        save_path_ds3 = os.path.join(script_dir, 'Q2_数据集3_分类明细与模糊处理表.csv')
        df_ds3.to_csv(save_path_ds3, index=False, encoding='utf-8-sig')

    if metrics_list:
        metrics_df = pd.DataFrame(metrics_list)
        save_path_metrics = os.path.join(script_dir, 'Q2_综合六维量化评价指标体系.csv')
        metrics_df.to_csv(save_path_metrics, index=False, encoding='utf-8-sig')
        
    print("\n✅ 所有任务圆满完成！六维指标已全部出炉。")