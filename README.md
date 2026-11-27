# 数维杯 2026 春季赛 B 题 · 解题代码

第十一届数维杯大学生数学建模挑战赛（2026 春季赛）B 题的数据处理与建模代码。

> 仓库里只有代码。赛题、附件数据集和论文不随仓库分发，请从赛事官方渠道获取。

## 目录

| 目录 | 内容 |
| --- | --- |
| `比赛/B题数据集/数据集/数据集1代码/` | 数据集 1 的文档解析：PDF（PyMuPDF）、Word、图片 OCR（easyocr）转文本 |
| `questionone/` | 问题一：文本清洗（`wash`）、TF-IDF 特征（`tfidf`、`tfidf2`）、K-Means 聚类（`k`、`k2`）、结果读取 |
| `questiontwo/` | 问题二：SVM 监督分类器（`监督分类器/`） |
| `questionthree/` | 问题三：指标量化（风险、紧迫性、必要性）与权重排序 |
| `second/` | 第二轮整理后的流程（问题一至三，含 pytesseract OCR 和绘图） |

## 运行

- Python 3.10+
- 依赖：pandas、numpy、scikit-learn、scipy、matplotlib、jieba、tqdm、joblib、python-docx、PyMuPDF、easyocr、pytesseract
- 代码里的数据路径都是相对仓库根目录写的（例如 `questionone\csv1`）。把对应数据放进这些目录后，在仓库根目录运行。
