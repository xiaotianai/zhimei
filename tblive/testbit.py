import os
import subprocess
import re

# 视频文件目录
video_directory = '720HDR_result' # 替换为你的视频文件夹路径
video_files = [f for f in os.listdir(video_directory) if f.endswith('.mp4')] # 假设视频文件是MP4格式

# 通过 FFmpeg 获取码率的正则表达式
bitrate_regex = re.compile(r'bitrate: (\d+) kb/s')

total_bitrate = 0
video_count = 0

for video_file in video_files:
    # 构建 FFmpeg 命令
    ffmpeg_cmd = f'/opt/transfix/ffmpeg-5.1.2.20240913/bin/ffmpeg -i "{os.path.join(video_directory, video_file)}" -f null -'

    # 执行 FFmpeg 命令
    process = subprocess.Popen(
        ffmpeg_cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    # 获取输出和错误信息
    _, stderr = process.communicate()
    stderr = stderr.decode('utf-8')

    # 从输出中检索平均码率
    bitrate_match = bitrate_regex.search(stderr)
    if bitrate_match:
        bitrate = int(bitrate_match.group(1))  # 码率单位是kbits/s
        print(f"文件 {video_file} 的码率: {bitrate} kb/s")
        total_bitrate += bitrate
        video_count += 1
    else:
        print(f"无法读取文件 {video_file} 的码率信息。")

# 计算平均码率
if video_count > 0:
    average_bitrate = total_bitrate / video_count
    print(f"所有视频文件的平均码率: {average_bitrate} kb/s")
else:
    print("没有视频文件或无法计算平均码率。")
