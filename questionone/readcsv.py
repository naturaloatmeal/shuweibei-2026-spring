import os
import pandas as pd

data1_folder = r"questionone\csv1"   # 替换为实际路径
doc_texts = []          # 存储每个文档的文本内容
file_names = []         # 存储对应的原始文件名（original_filename）

for filename in os.listdir(data1_folder):
    if not filename.endswith('.csv'):
        continue

    file_path = os.path.join(data1_folder, filename)
    try:
        df = pd.read_csv(file_path, encoding='utf-8-sig')
    except Exception as e:
        print(f"读取文件 {filename} 失败: {e}")
        continue

    # 检查必需的列是否存在
    if 'content' not in df.columns or 'original_filename' not in df.columns:
        print(f"文件 {filename} 缺少 'content' 或 'original_filename' 列，跳过")
        continue

    # 遍历每一行
    for idx, row in df.iterrows():
        content = row['content']
        # 处理 content：确保是字符串，NaN 则转为空字符串
        if pd.isna(content):
            content = ""
        else:
            content = str(content)

        orig_name = row['original_filename']
        # 同样处理 original_filename
        if pd.isna(orig_name):
            orig_name = ""
        else:
            orig_name = str(orig_name)

        doc_texts.append(content)
        file_names.append(orig_name)

print(f"共读取 {len(doc_texts)} 个文档")