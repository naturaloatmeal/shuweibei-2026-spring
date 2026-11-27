import os
import csv
import io
import fitz  # PyMuPDF
import pandas as pd
import docx
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

global_reader = None

PROCESSED_LOG = r"questiontwo\processed.log"

def load_processed(log_path):
    if not os.path.exists(log_path):
        return set()
    with open(log_path, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())

def append_processed(log_path, file_path):
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(file_path + "\n")

def init_worker(gpu_enabled=True):
    """初始化进程池，加载 EasyOCR 模型"""
    global global_reader
    import easyocr
    global_reader = easyocr.Reader(['ch_sim', 'en'], gpu=gpu_enabled)

def process_image(file_path):
    global global_reader
    results = global_reader.readtext(file_path, detail=0)
    return "\n".join(results)

def process_pdf(file_path):
    global global_reader
    text_content = []
    with fitz.open(file_path) as pdf_doc:
        for page in pdf_doc:
            page_text = page.get_text("text").strip()
            if len(page_text) < 50:
                pix = page.get_pixmap(dpi=150)
                img_bytes = pix.tobytes("png")
                ocr_results = global_reader.readtext(img_bytes, detail=0)
                text_content.append("\n".join(ocr_results))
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
    ext = os.path.splitext(file_path)[-1].lower()
    base_name = os.path.basename(file_path)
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
        
    out_csv_path = os.path.join(output_dir, f"{name_without_ext}.csv")
    
    try:
        with open(out_csv_path, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["original_filename", "file_type", "status", "content"])
            writer.writerow([base_name, ext, status, content])
        # 写入成功才记录日志
        append_processed(PROCESSED_LOG, file_path)
    except Exception as write_err:
        status = f"CSV_WRITE_FAILED: {str(write_err)}"
        
    return {"file_name": base_name, "status": status}

def main():
    # ---------------- 配置区域 ----------------
    INPUT_DIR = r"questiontwo\data3"
    OUTPUT_DIR = r"questiontwo\csv3"
    MAX_WORKERS = 2
    # ------------------------------------------

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 读取日志，跳过已处理
    processed = load_processed(PROCESSED_LOG)

    all_files = []
    for root, dirs, files in os.walk(INPUT_DIR):
        for f in files:
            path = os.path.join(root, f)
            if path not in processed:
                all_files.append(path)
            
    print(f"找到 {len(all_files)} 个未处理文件，准备开始处理...")

    with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=init_worker) as executor:
        future_to_file = {executor.submit(worker_main, path, OUTPUT_DIR): path for path in all_files}
        
        with tqdm(total=len(all_files), desc="文件转换进度") as pbar:
            for future in as_completed(future_to_file):
                result = future.result()
                pbar.update(1)
                
                if "FAILED" in result['status']:
                    tqdm.write(f"处理失败: {result['file_name']} -> {result['status']}")

    print(f"\n全部处理完成！CSV 已保存在: {OUTPUT_DIR}")

if __name__ == '__main__':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
    main()