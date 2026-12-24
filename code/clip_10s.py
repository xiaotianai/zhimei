import os
import subprocess

# 定义输入文件夹和输出文件夹
input_folder = "真人数字人"
output_folder = "真人数字人_10s"

# 创建输出文件夹（如果不存在）
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 遍历输入文件夹中的所有文件
for filename in os.listdir(input_folder):
    if filename.endswith(('.mp4', '.avi', '.mkv', '.mov')):  # 可以根据需要添加更多支持的视频格式
        input_file = os.path.join(input_folder, filename)
        output_file = os.path.join(output_folder, filename)
        
        # FFmpeg 命令
        ffmpeg_command = [
            '/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg',
            '-i', input_file,
            '-t', '10',  # 裁剪前 10 秒
            '-c', 'copy',  # 直接复制视频和音频流，不重新编码
            '-y',
            output_file
        ]
        
        try:
            # 执行 FFmpeg 命令
            subprocess.run(ffmpeg_command, check=True)
            print(f"Successfully trimmed {filename}")
        except subprocess.CalledProcessError as e:
            print(f"Error trimming {filename}: {e}")