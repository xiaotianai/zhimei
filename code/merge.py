import os
import subprocess

# 定义输入文件夹路径
folder1 = "generated_videos_sr_ffmpeg"
folder2 = "generated_videos_sr_2_0.7"
folder3 = "generated_videos_sr_2"  # 请替换为实际的第三个文件夹路径

# 定义输出文件夹路径
output_dir = "merged_videos"
os.makedirs(output_dir, exist_ok=True)

# 获取三个文件夹中的视频文件列表
files1 = [f for f in os.listdir(folder1) if f.endswith(('.mp4', '.mov'))]
files2 = [f for f in os.listdir(folder2) if f.endswith(('.mp4', '.mov'))]
files3 = [f for f in os.listdir(folder3) if f.endswith(('.mp4', '.mov'))]

# 找到三个文件夹中共同存在的视频文件
common_files = set()
for f in files1:
    name = os.path.splitext(f)[0]
    if name + '.mp4' in files2 and name + '.mp4' in files3:
        common_files.add(name)

# for f in files1:
#     name = os.path.splitext(f)[0]
#     if name + '.mov' in files2:
#         common_files.add(name)

# 遍历共同存在的视频文件
for filename in common_files:
    # 构建输入文件路径
    video1 = os.path.join(folder1, f"{filename}.mp4")
    video2 = os.path.join(folder2, f"{filename}.mp4")
    video3 = os.path.join(folder3, f"{filename}.mp4")
    
    # 构建输出文件路径
    # 构建输出文件路径
    output_video = os.path.join(output_dir, f"merged_{filename}.mp4")
    
    # 构建 ffmpeg 命令
    ffmpeg_cmd = [
        "/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg",
        "-i", video1,
        "-i", video2,
        "-i", video3,
        "-filter_complex", "[1:v]scale=iw:ih[v2];[2:v]scale=iw:ih[v3];[0:v][v2][v3]hstack=3",
        # "-filter_complex", "[0:v][1:v]hstack=2",
        "-c:v", "libx264",
        "-crf", "20",
        "-y",
        output_video
    ]
    
    # 执行 ffmpeg 命令
    try:
        subprocess.run(ffmpeg_cmd, check=True)
        print(f"文件 {filename} 合并完成，输出文件: {output_video}")
    except subprocess.CalledProcessError as e:
        print(f"合并文件 {filename} 时出错: {e}")

print("所有文件合并完成。")