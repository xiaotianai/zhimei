import cv2

def video_gaussian_blur(input_video_path, output_video_path, blur_kernel=(25, 25), sigmaX=12):
    """
    :param input_video_path: 输入视频路径
    :param output_video_path: 输出模糊视频
    :param blur_kernel: 模糊核尺寸，必须是奇数 (15,15) (25,25) 越大越糊
    :param sigmaX: 高斯标准差，值越大模糊越强
    """
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise FileNotFoundError("无法打开输入视频")

    # 获取视频基础信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 编码器 mp4
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 高斯模糊核心
        blur_frame = cv2.GaussianBlur(frame, blur_kernel, sigmaX=sigmaX)
        writer.write(blur_frame)

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"已处理 {frame_idx}/{total_frames} 帧")

    cap.release()
    writer.release()
    print(f"模糊完成，输出文件：{output_video_path}")

if __name__ == "__main__":
    # 调用示例
    INPUT = "input/youtu6.mp4"
    OUTPUT = "result/youtu6.mp4"
    # 核越大、sigma越大，画面越模糊
    video_gaussian_blur(INPUT, OUTPUT, blur_kernel=(3, 3), sigmaX=1)