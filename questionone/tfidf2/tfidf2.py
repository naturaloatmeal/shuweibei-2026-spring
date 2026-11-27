import os
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

# 路径
csv_path = r"questionone\tokenized_docs.csv"
stopword_path = r"questionone\stopwords.txt"
out_dir = r"questionone\tfidf2"

# 确保输出目录存在
os.makedirs(out_dir, exist_ok=True)

# 读停用词
with open(stopword_path, "r", encoding="utf-8") as f:
    stopwords = set(line.strip() for line in f if line.strip())

# 读CSV（第二列 tokenized_content）
df = pd.read_csv(csv_path, encoding="utf-8")
docs = df["tokenized_content"].fillna("").astype(str).tolist()

# CSV 已分词，空格切分 + 去停用词
def space_tokenizer(text):
    return [w for w in text.split() if w and w not in stopwords]

vectorizer = TfidfVectorizer(
    tokenizer=space_tokenizer,
    ngram_range=(1, 2),
    min_df=1,
    max_df=0.9
)

tfidf_matrix = vectorizer.fit_transform(docs)
feature_names = vectorizer.get_feature_names_out()

# 保存 npz
npz_path = os.path.join(out_dir, "tfidf_matrix.npz")
save_npz(npz_path, tfidf_matrix)

# 保存 pkl（向量器 + 词表）
pkl_path = os.path.join(out_dir, "tfidf_vectorizer.pkl")
with open(pkl_path, "wb") as f:
    pickle.dump(
        {
            "vectorizer": vectorizer,
            "feature_names": feature_names
        },
        f
    )

print("已保存：")
print("NPZ:", npz_path)
print("PKL:", pkl_path)
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

# 路径
csv_path = r"questionone\tokenized_docs.csv"
stopword_path = r"questionone\stopwords.txt"
out_dir = r"questionone\tfidf2"

# 确保输出目录存在
os.makedirs(out_dir, exist_ok=True)

# 读停用词
with open(stopword_path, "r", encoding="utf-8") as f:
    stopwords = set(line.strip() for line in f if line.strip())

# 读CSV（第二列 tokenized_content）
df = pd.read_csv(csv_path, encoding="utf-8")
docs = df["tokenized_content"].fillna("").astype(str).tolist()

# CSV 已分词，空格切分 + 去停用词
def space_tokenizer(text):
    return [w for w in text.split() if w and w not in stopwords]

vectorizer = TfidfVectorizer(
    tokenizer=space_tokenizer,
    ngram_range=(1, 2),
    min_df=1,
    max_df=0.9
)

tfidf_matrix = vectorizer.fit_transform(docs)
feature_names = vectorizer.get_feature_names_out()

# 保存 npz
npz_path = os.path.join(out_dir, "tfidf_matrix.npz")
save_npz(npz_path, tfidf_matrix)

# 保存 pkl（向量器 + 词表）
pkl_path = os.path.join(out_dir, "tfidf_vectorizer.pkl")
with open(pkl_path, "wb") as f:
    pickle.dump(
        {
            "vectorizer": vectorizer,
            "feature_names": feature_names
        },
        f
    )

print("已保存：")
print("NPZ:", npz_path)
print("PKL:", pkl_path)