import os
import subprocess
import cv2
def create_video_from_frames(input_folder, output_video, fps):
    """使用 FFmpeg 将帧拼接成一个视频."""
    ffmpeg_concat_command = [
        '/usr/local/bin/ffmpeg',
        '-framerate', str(fps),
        '-start_number', str(1),
        '-vsync', '0',
        '-i', os.path.join(input_folder, 'frame%08d_BasicVSRPP.png'),
        '-c:v', 'libx265',
        '-pix_fmt', 'yuv420p',
        '-crf', '36',
        output_video
    ]
    print(f"Creating video {output_video} from frames in {input_folder}...")
    subprocess.run(ffmpeg_concat_command)

def process_all_subfolders(master_folder, output_folder, fps):
    """遍历主文件夹中的每一个子文件夹，并生成对应的输出视频."""



    for subfolder in os.listdir(master_folder):
        subfolder_path = os.path.join(master_folder, subfolder)
        # 检查是否是目录
        if os.path.isdir(subfolder_path):
            # 为每个子文件夹生成对应的视频文件名
            output_video = os.path.join(output_folder, f"{subfolder}.mp4")
            ref_video=os.path.join(fps_ref_folder,f"{subfolder}.mp4")
            video = cv2.VideoCapture(ref_video)  
            fps  = video.get(cv2.CAP_PROP_FPS)
            create_video_from_frames(subfolder_path, output_video, fps)

# 调用示例
            
master_folder = "/mnt/nfs1/ziqian/temporal_data/pro_src_gan"  # 主文件夹路径
output_folder = "/mnt/nfs1/ziqian/temporal_data/pro_src_gan_mp4"  # 输出视频文件夹路径
fps_ref_folder="/mnt/nfs1/ziqian/temporal_data/pro_src"

# 确保输出文件夹存在
os.makedirs(output_folder, exist_ok=True)


# 处理所有子文件夹
process_all_subfolders(master_folder, output_folder, fps=25)