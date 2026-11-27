import os
import re
import jieba
import pandas as pd

# 定义清洗分词函数（放在最外面）
def clean_and_tokenize(text, stopwords, max_len=300000):
    if not isinstance(text, str):
        text = str(text)
    if len(text) > max_len:
        text = text[:max_len]        # 截断长文本，避免卡死
    # 去除英文字母和数字
    text = re.sub(r'[a-zA-Z0-9]+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = jieba.cut(text)
    words = [w for w in words if w not in stopwords and len(w) > 1]
    return ' '.join(words)

def clean_and_tokenize(text, stopwords, max_len=300000):
    if not isinstance(text, str):
        text = str(text)
    if len(text) > max_len:
        text = text[:max_len]
    text = re.sub(r'[a-zA-Z0-9]+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = jieba.cut(text)
    words = [w for w in words if w not in stopwords and len(w) > 1]
    return ' '.join(words)

# 主程序入口
if __name__ == '__main__':
    # 可选：开启并行分词（必须放在 if __name__ 内部）
    # jieba.enable_parallel(4)

    # 1. 读取数据
    data1_folder = r"questionone\csv1"
    doc_texts = []
    file_names = []
    for filename in os.listdir(data1_folder):
        if not filename.endswith('.csv'):
            continue
        file_path = os.path.join(data1_folder, filename)
        try:
            df = pd.read_csv(file_path, encoding='utf-8-sig')
        except Exception as e:
            print(f"读取文件 {filename} 失败: {e}")
            continue
        if 'content' not in df.columns or 'original_filename' not in df.columns:
            print(f"文件 {filename} 缺少 'content' 或 'original_filename' 列，跳过")
            continue
        for idx, row in df.iterrows():
            content = row['content']
            if pd.isna(content):
                content = ""
            else:
                content = str(content)
            orig_name = row['original_filename']
            if pd.isna(orig_name):
                orig_name = ""
            else:
                orig_name = str(orig_name)
            doc_texts.append(content)
            file_names.append(orig_name)
    print(f"共读取 {len(doc_texts)} 个文档")

    # 2. 加载停用词表
    stopword_path = r"questionone\stopword.txt"
    stopwords = set()
    if os.path.exists(stopword_path):
        with open(stopword_path, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word:
                    stopwords.add(word)
        print(f"加载停用词表，共 {len(stopwords)} 个词")
    else:
        print(f"警告：未找到停用词文件 {stopword_path}，使用基础停用词集")
        stopwords = {'的','了','和','是','在','也','都','个','这','那','有','就','不','与','或','及','等'}

    # 3. 清洗分词
    tokenized_docs = [] 
    for i, text in enumerate(doc_texts):
        if i % 100 == 0:
            print(f"已处理 {i}/{len(doc_texts)}")
        tokenized_docs.append(clean_and_tokenize(text, stopwords))

    # ========== 保存结果 ==========
    # 保存为 CSV
    df_out = pd.DataFrame({
        'original_filename': file_names,
        'tokenized_content': tokenized_docs
    })
    csv_path = r"questionone\tokenized_docs.csv"
    df_out.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"CSV 已保存：{csv_path}")

    # 同时保存为 pickle（可选）
    import pickle
    pkl_path = r"questionone\tokenized_docs.pkl"
    with open(pkl_path, 'wb') as f:
        pickle.dump((file_names, tokenized_docs), f)
    print(f"Pickle 已保存：{pkl_path}")