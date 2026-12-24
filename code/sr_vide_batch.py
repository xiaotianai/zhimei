import cv2
import numpy as np
import onnxruntime
import subprocess
import os
from tqdm import tqdm

# ====================== 配置 ======================
MODEL_PATH = "tblive/onnx/sr_1.0.onnx"  # 1.5倍超分
INPUT_FOLDER = "/mnt/workspace/tianlang/VQA_pytorch/YouHQ40_videos"  # 输入视频文件夹
OUTPUT_FOLDER = "/mnt/workspace/tianlang/VQA_pytorch/YouHQ40_videos_gansr"  # 输出超分文件夹
SCALE = 2.0  # 2倍超分
VIDEO_EXTS = [".mp4", ".MP4", ".mov", ".MOV", ".avi", ".AVI", ".mkv", ".MKV"]
FFMPEG_PATH = "ffmpeg"
# ==================================================

providers = ['CUDAExecutionProvider']
# 加载模型（只加载一次，提速）
ort_session = onnxruntime.InferenceSession(MODEL_PATH, providers=providers)

# 创建输出文件夹
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# 获取文件夹里所有视频
def get_video_files(folder):
    files = []
    for f in os.listdir(folder):
        if any(f.endswith(ext) for ext in VIDEO_EXTS):
            files.append(os.path.join(folder, f))
    return sorted(files)

video_list = get_video_files(INPUT_FOLDER)
print(f"✅ 找到 {len(video_list)} 个视频待处理")

# 超分单帧函数
def sr_frame(frame, ort_session):

    bgr_yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    img_y, img_u, img_v = cv2.split(bgr_yuv)

    img_y_np = img_y.astype(np.float32) / 255.0
    img_y_np_expanded = np.expand_dims(np.expand_dims(img_y_np, axis=0), axis=0)

    ort_inputs = {ort_session.get_inputs()[0].name: img_y_np_expanded}
    ort_outs = ort_session.run(None, ort_inputs)
    img_out_y = ort_outs[0]

    img_out_y_np = (img_out_y[0, 0] * 255.0).clip(0, 255).astype(np.uint8)
    h, w = img_out_y_np.shape

    img_u_resized = cv2.resize(img_u, (w, h), interpolation=cv2.INTER_LINEAR)
    img_v_resized = cv2.resize(img_v, (w, h), interpolation=cv2.INTER_LINEAR)

    final_img_yuv = cv2.merge([img_out_y_np, img_u_resized, img_v_resized])
    final_img_bgr = cv2.cvtColor(final_img_yuv, cv2.COLOR_YUV2BGR)
    return final_img_bgr

# 批量处理
for idx, video_path in enumerate(video_list):
    video_name = os.path.basename(video_path)
    output_path = os.path.join(OUTPUT_FOLDER, video_name)

    print(f"\n🎬 处理 [{idx+1}/{len(video_list)}]: {video_name}")

    # 打开视频
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_w = int(width * SCALE)
    out_h = int(height * SCALE)

    # FFmpeg 管道
    ffmpeg_cmd = [
        FFMPEG_PATH,
        '-y',
        '-f', 'rawvideo',
        '-pix_fmt', 'bgr24',
        '-s', f'{out_w}x{out_h}',
        '-r', str(fps),
        '-i', '-',
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '20',
        '-pix_fmt', 'yuv420p',
        output_path
    ]
    process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    # 逐帧处理
    for _ in tqdm(range(total_frames), desc="超分中"):
        ret, frame = cap.read()
        if not ret:
            break
        sr_out = sr_frame(frame, ort_session)
        process.stdin.write(sr_out.tobytes())

    # 释放
    cap.release()
    process.stdin.close()
    process.wait()
    print(f"✅ 完成: {output_path}")

print("\n🎉 所有视频超分完成！")