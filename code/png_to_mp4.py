import cv2
import os

def create_video_from_frames(input_folder, output_video_path, fps=25):
    # 获取输入文件夹中所有图像文件的列表
    images = [img for img in os.listdir(input_folder) if img.endswith(".png") or img.endswith(".jpg")]
    images.sort()  # 确保按顺序处理

    # 读取第一张图像以获取视频帧的尺寸
    first_image_path = os.path.join(input_folder, images[0])
    frame = cv2.imread(first_image_path)
    height, width, layers = frame.shape

    # 定义视频编码器和创建 VideoWriter 对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 或者使用 'XVID', 'X264' 等编码器
    video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # 遍历所有图像文件并写入视频
    for image in images:
        img_path = os.path.join(input_folder, image)
        frame = cv2.imread(img_path)
        video.write(frame)

    # 释放资源
    video.release()
    print(f"Video saved to {output_video_path}")

# 使用示例
input_folder = 'dongge_output_repair_short_images'  # 图像帧所在文件夹
output_video_path = 'dongge_output_video.mp4'  # 输出视频文件路径
create_video_from_frames(input_folder, output_video_path, fps=25)