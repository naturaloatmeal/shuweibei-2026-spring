import os
import csv
import io
import fitz  # PyMuPDF
import pandas as pd
import docx
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

global_reader = None

def init_worker(gpu_enabled=True):
    """初始化进程池，加载 EasyOCR 模型"""
    global global_reader
    import easyocr
    global_reader = easyocr.Reader(['ch_sim', 'en'], gpu=gpu_enabled)

def do_ocr_with_layout(img_bytes):
    """
    核心算法：基于坐标重构行列，尽最大可能还原表格排版
    """
    global global_reader
    # detail=1 会返回 [([坐标四个点], 文本, 置信度), ...]
    raw_results = global_reader.readtext(img_bytes, detail=1)
    
    if not raw_results:
        return ""
        
    # 1. 提取所有文本块的信息 [x_min, y_center, height, text]
    blocks = []
    for bbox, text, prob in raw_results:
        # 提取当前文本块的上下左右边界
        y_min = min(pt[1] for pt in bbox)
        y_max = max(pt[1] for pt in bbox)
        x_min = min(pt[0] for pt in bbox)
        
        y_center = (y_min + y_max) / 2.0  # 计算Y轴中心点
        height = y_max - y_min            # 计算文本块高度
        blocks.append({
            'x_min': x_min,
            'y_center': y_center,
            'height': height,
            'text': text
        })
        
    # 2. 从上到下，按 y_center 排序，准备分行
    blocks.sort(key=lambda b: b['y_center'])
    
    lines = []
    current_line = []
    
    for block in blocks:
        if not current_line:
            current_line.append(block)
            continue
            
        # 计算当前行已存在块的平均 Y 中心点和平均高度
        avg_y_center = sum(b['y_center'] for b in current_line) / len(current_line)
        avg_height = sum(b['height'] for b in current_line) / len(current_line)
        
        # 如果当前块的 Y 中心与当前行的差距非常小（小于行高的 0.5 倍）
        # 我们就认为它们在同一行
        if abs(block['y_center'] - avg_y_center) < (avg_height * 0.5):
            current_line.append(block)
        else:
            # 差距较大，说明换行了。保存当前行，开启新的一行
            lines.append(current_line)
            current_line = [block]
            
    # 把最后一行也加进去
    if current_line:
        lines.append(current_line)
        
    # 3. 对每一行内的块按 X 坐标（从左到右）排序，并拼接
    final_text = []
    for line in lines:
        line.sort(key=lambda b: b['x_min'])
        # 同一行的元素，使用制表符 (\t) 或者 逗号+空格 隔开
        # 这样在 CSV 中能有最好的表格感
        line_text = "\t".join([b['text'] for b in line])
        final_text.append(line_text)
        
    return "\n".join(final_text)


def process_image(file_path):
    """处理图片 (png, jpg)，包含排版还原"""
    # 解决 Windows 下中文路径问题
    with open(file_path, 'rb') as f:
        img_bytes = f.read()
    return do_ocr_with_layout(img_bytes)


def process_pdf(file_path):
    """处理 PDF，扫描件同样采用排版还原"""
    text_content = []
    with fitz.open(file_path) as pdf_doc:
        for page in pdf_doc:
            page_text = page.get_text("text").strip()
            
            # 如果提取的纯文本过少，判定为扫描页，转图片进行布局 OCR
            if len(page_text) < 50:
                matrix = fitz.Matrix(2, 2) 
                pix = page.get_pixmap(matrix=matrix)
                img_bytes = pix.tobytes("png")
                # 调用带排版还原的 OCR 函数
                page_result = do_ocr_with_layout(img_bytes)
                text_content.append(page_result)
            else:
                text_content.append(page_text)
                
    return "\n\n".join(text_content)

def process_docx(file_path):
    doc = docx.Document(file_path)
    return "\n".join([paragraph.text for paragraph in doc.paragraphs])

def process_xlsx(file_path):
    all_sheets = pd.read_excel(file_path, sheet_name=None)
    text_content = []
    for sheet_name, df in all_sheets.items():
        text_content.append(f"--- Sheet: {sheet_name} ---")
        csv_str = df.to_csv(index=False)
        text_content.append(csv_str)
    return "\n".join(text_content)

def process_txt(file_path):
    for encoding in ['utf-8', 'gbk', 'utf-16']:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别的 TXT 编码")

def worker_main(file_path, output_dir):
    """
    工作进程：处理单个文件，并直接保存为独立的 CSV 文件
    """
    ext = os.path.splitext(file_path)[-1].lower()
    base_name = os.path.basename(file_path)
    # 获取不带后缀的文件名，例如 d0001
    name_without_ext = os.path.splitext(base_name)[0] 
    
    content = ""
    status = "SUCCESS"
    
    try:
        if ext in ['.png', '.jpg', '.jpeg']:
            content = process_image(file_path)
        elif ext == '.pdf':
            content = process_pdf(file_path)
        elif ext == '.docx':
            content = process_docx(file_path)
        elif ext == '.xlsx':
            content = process_xlsx(file_path)
        elif ext == '.txt':
            content = process_txt(file_path)
        else:
            status = "SKIPPED: 不支持的格式"
    except Exception as e:
        status = f"FAILED: {str(e)}"
        content = ""
        
    # 如果处理成功（或即便提取为空），我们都生成对应的 CSV 文件
    # 输出路径: 比如 output_dir/d0001.csv
    out_csv_path = os.path.join(output_dir, f"{name_without_ext}.csv")
    
    try:
        with open(out_csv_path, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            # 写入统一的表头
            writer.writerow(["original_filename", "file_type", "status", "content"])
            # 写入内容（把一大段文本作为一个单元格数据写入，保证统一格式）
            writer.writerow([base_name, ext, status, content])
    except Exception as write_err:
        status = f"CSV_WRITE_FAILED: {str(write_err)}"
        
    return {"file_name": base_name, "status": status}

def main():
    # ---------------- 配置区域 ----------------
    INPUT_DIR = r"比赛\B题数据集\数据集\数据集1：历史真实文件数据"  # 替换为真实的源文件路径
    OUTPUT_DIR = r"比赛\B题数据集\数据集\csv1"     # 输出文件夹
    
    MAX_WORKERS = 3 
    # ------------------------------------------

    # 如果输出文件夹不存在，自动创建它
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 扫描目录下所有文件
    all_files = []
    for root, dirs, files in os.walk(INPUT_DIR):
        for f in files:
            all_files.append(os.path.join(root, f))
            
    print(f"找到 {len(all_files)} 个文件，准备开始处理...")

    # 2. 启动多进程池
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=init_worker) as executor:
        # 提交任务，将 output_dir 传给 worker
        future_to_file = {executor.submit(worker_main, path, OUTPUT_DIR): path for path in all_files}
        
        # 进度条
        with tqdm(total=len(all_files), desc="文件转换进度") as pbar:
            for future in as_completed(future_to_file):
                result = future.result()
                pbar.update(1)
                
                if "FAILED" in result['status']:
                    tqdm.write(f"处理失败: {result['file_name']} -> {result['status']}")

    print(f"\n全部处理完成！3000多个 CSV 已保存在: {OUTPUT_DIR}")

if __name__ == '__main__':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
    main()