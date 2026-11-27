import os
import urllib.request
import re
import threading
import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# 日志锁，防止多线程同时写 "已处理名单" 出错
log_lock = threading.Lock()
# 打印和详细日志锁，防止多线程同时写 "详细日志" 导致文字错乱
print_lock = threading.Lock()

def safe_print_and_log(msg, detail_log_file):
    """线程安全的打印并写入详细日志函数"""
    with print_lock:
        print(msg)
        # 同时将信息追加写入到详细日志文件中
        with open(detail_log_file, 'a', encoding='utf-8') as f:
            # 加上时间戳让日志更专业
            time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"[{time_str}] {msg}\n")

def process_single_txt(txt_filename, input_folder, output_folder, log_file, detail_log_file):
    txt_file_path = os.path.join(input_folder, txt_filename)
    
    # 1. 读取文件内容
    try:
        with open(txt_file_path, 'r', encoding='utf-8') as file:
            content = file.read()
    except Exception as e:
        safe_print_and_log(f"❌ [读取失败] {txt_filename} (错误: {e})", detail_log_file)
        return txt_filename

    # 2. 提取 URL
    urls = re.findall(r'(https?://[^\s]+)', content)
    
    if not urls:
        # 记录到已处理名单
        with log_lock:
            with open(log_file, 'a', encoding='utf-8') as log:
                log.write(txt_filename + '\n')
        safe_print_and_log(f"⏩ [{txt_filename}] 跳过 (未找到 URL)", detail_log_file)
        return txt_filename

    # 3. 开始下载该文件中的所有 URL
    success_count = 0
    fail_count = 0
    
    for i, url in enumerate(urls):
        try:
            # 生成文件名
            filename = url.split('/')[-1]
            if not filename or '?' in filename or '=' in filename:
                base_name = txt_filename.replace('.txt', '')
                filename = f"{base_name}_dl_{i+1}"
            
            save_path = os.path.join(output_folder, filename)
            
            # 伪装成浏览器并设置 15 秒超时
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            with urllib.request.urlopen(req, timeout=15) as response, open(save_path, 'wb') as out_file:
                out_file.write(response.read())
            
            success_count += 1
            # 打印并记录成功详情
            safe_print_and_log(f"✅ [成功] {txt_filename} -> 下载保存为: {filename}", detail_log_file)
            
        except Exception as e:
            fail_count += 1
            # 打印并记录失败详情
            safe_print_and_log(f"❌ [失败] {txt_filename} -> 链接: {url} (原因: {e})", detail_log_file)

    # 4. 当前 txt 文件的所有链接下载完毕后，写入已处理名单
    with log_lock:
        with open(log_file, 'a', encoding='utf-8') as log:
            log.write(txt_filename + '\n')

    # 返回该文件的最终统计结果
    safe_print_and_log(f"📌 [{txt_filename}] 总结: 成功 {success_count} 个, 失败 {fail_count} 个。", detail_log_file)
    return txt_filename

def main(input_folder, output_folder, log_file, detail_log_file, max_threads):
    if not os.path.exists(input_folder):
        print(f"错误: 找不到输入文件夹 '{input_folder}'")
        return
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 在详细日志开始处画一条分割线，区分每次运行
    with open(detail_log_file, 'a', encoding='utf-8') as f:
        f.write(f"\n\n{'='*20} 新的下载任务开始: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {'='*20}\n")

    processed_files = set()
    if os.path.exists(log_file):
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                processed_files.add(line.strip())
        print(f"已读取进度，将跳过 {len(processed_files)} 个已处理的 txt 文件。\n")

    all_files = os.listdir(input_folder)
    txt_files = [
        f for f in all_files 
        if f.lower().endswith('.txt') 
        and f != os.path.basename(log_file) 
        and f != os.path.basename(detail_log_file)
        and f not in processed_files
    ]
    
    if not txt_files:
        print("没有需要处理的 .txt 文件。")
        return

    print(f"🚀 开始多线程任务，共有 {len(txt_files)} 个 txt 文件，并发线程数: {max_threads}\n")
    print("-" * 50)

    # 启动多线程
    with ThreadPoolExecutor(max_workers=max_threads) as executor:
        future_to_file = {
            executor.submit(process_single_txt, txt, input_folder, output_folder, log_file, detail_log_file): txt 
            for txt in txt_files
        }
        
        for future in as_completed(future_to_file):
            try:
                future.result()
            except Exception as e:
                safe_print_and_log(f"⚠️ 发生未知严重错误: {e}", detail_log_file)

    print("-" * 50)
    print(f"🎉 所有文件及链接处理完毕！详细信息已保存至: {detail_log_file}")

if __name__ == '__main__':
    # ================= 配置区 =================
    INPUT_FOLDER = r'sata1' 
    OUTPUT_FOLDER = r'txtpicture'
    
    # 记录哪些txt文件已经读过的“断点续传”名单
    LOG_FILE = r'processed_records.txt'
    
    # 【新增】详细记录每一个成功/失败链接的日志文件
    DETAIL_LOG_FILE = r'download_details.txt'
    
    # 根据电脑性能和网络设置线程数，50~100通常都没问题
    MAX_THREADS = 1200
 
    # ==========================================
    
    main(INPUT_FOLDER, OUTPUT_FOLDER, LOG_FILE, DETAIL_LOG_FILE, MAX_THREADS)