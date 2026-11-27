import os
import shutil
import re

def move_successful_files(log_file, source_folder, target_folder):
    # 1. 检查日志文件是否存在
    if not os.path.exists(log_file):
        print(f"错误: 找不到日志文件 '{log_file}'")
        return

    # 2. 如果目标文件夹不存在，创建它
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)
        print(f"已创建目标文件夹: {target_folder}")

    # 3. 解析日志文件，提取所有含有成功记录的 txt 文件名
    successful_files = set() # 使用 set 集合自动去重
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                # 匹配类似: [2026-05-08 17:04:13] ✅ [成功] D1041.txt -> 下载保存为: ...
                if "✅ [成功]" in line:
                    # 用正则提取 "✅ [成功]" 和 "->" 之间的文件名
                    match = re.search(r'✅ \[成功\]\s+(.*?\.txt)\s+->', line)
                    if match:
                        filename = match.group(1).strip()
                        successful_files.add(filename)
    except Exception as e:
        print(f"读取日志文件时发生错误: {e}")
        return

    if not successful_files:
        print("🤔 日志中没有找到任何成功的记录！")
        return

    print(f"🔎 在日志中共找到 {len(successful_files)} 个包含成功链接的 txt 文件，准备移动...\n")

    # 4. 开始移动文件
    moved_count = 0
    missing_count = 0

    for filename in successful_files:
        src_path = os.path.join(source_folder, filename)
        dst_path = os.path.join(target_folder, filename)

        # 检查文件是否还在原文件夹中
        if os.path.exists(src_path):
            try:
                shutil.move(src_path, dst_path)
                print(f"🚚 已移动: {filename}")
                moved_count += 1
            except Exception as e:
                print(f"❌ 移动失败: {filename} (错误: {e})")
        else:
            # 文件可能已经被前面的“失败转移脚本”移走，或者被删除了
            missing_count += 1

    print("\n" + "="*40)
    print(f"✅ 处理完毕！")
    print(f"成功移动: {moved_count} 个文件")
    if missing_count > 0:
        print(f"提示: 有 {missing_count} 个文件在原文件夹中未找到 (可能已被其他脚本移走)")
    print(f"成功的文件已全部转移至: {target_folder}")
    print("="*40)

if __name__ == '__main__':
    # ================= 配置区 =================
    
    # 您的日志文件路径
    LOG_FILE = r'picturesource_details.doc'
    
    # 包含大量 txt 文件的原始文件夹路径
    SOURCE_FOLDER = r'sata1'
    
    # 您想把【成功】的 txt 转移到的新文件夹路径
    TARGET_FOLDER = r'picturesource'
    
    # ==========================================
    
    move_successful_files(LOG_FILE, SOURCE_FOLDER, TARGET_FOLDER)