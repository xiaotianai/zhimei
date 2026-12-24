import cv2
import numpy as np
import onnxruntime
import subprocess
from tqdm import tqdm

# ====================== 配置 ======================
MODEL_PATH = "tblive/onnx/tblive_repair.onnx"  # 2倍超分
INPUT_VIDEO = "lq.mp4"
OUTPUT_VIDEO = "output_sr.mp4"
SCALE = 1  # 2倍超分
# ==================================================
alpha_value = 1.0  # 强度控制参数  0为增强效果最弱，1为最强，为了解决某些case会出现锐化过度的问题
alpha_np = np.array([[alpha_value]], dtype=np.float32)  # 形状 [1,1]

providers = ['CUDAExecutionProvider']
sess_options = onnxruntime.SessionOptions()
# sess_options.intra_op_num_threads = 16  # 根据你的CPU核心数设置 8/12/16
# sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
# sess_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
# 加载模型
ort_session = onnxruntime.InferenceSession(MODEL_PATH, sess_options=sess_options, providers=providers)

# 打开输入视频
cap = cv2.VideoCapture(INPUT_VIDEO)
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# 超分后尺寸
out_w = int(width * SCALE)
out_h = int(height * SCALE)

target_size = (out_w, out_h)

# ====================== FFmpeg H.264 管道 ======================
# 强制输出 H.264 编码，全平台兼容
ffmpeg_cmd = [
    '/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg',
    '-y',  # 覆盖输出
    '-f', 'rawvideo',  # 原始帧格式
    '-pix_fmt', 'bgr24',  # OpenCV 格式
    '-s', f'{out_w}x{out_h}',
    '-r', str(fps),
    '-i', '-',
    '-c:v', 'libx264',  # 核心：H.264 编码
    '-preset', 'fast',
    '-crf', '20',  # 高质量
    '-pix_fmt', 'yuv420p',
    OUTPUT_VIDEO
]

# 启动 FFmpeg 管道
process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
# ================================================================

print(f"输入: {width}x{height}")
print(f"输出: {out_w}x{out_h} H.264")

for _ in tqdm(range(total_frames)):
    ret, frame = cap.read()
    if not ret:
        break

    # ===================== 你的超分逻辑（完全不变） =====================
    bgr_yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    img_y, img_u, img_v = cv2.split(bgr_yuv)

    img_y_np = img_y.astype(np.float32) / 255.0
    img_y_np_expanded = np.expand_dims(np.expand_dims(img_y_np, axis=0), axis=0)

    ort_inputs = {ort_session.get_inputs()[0].name: img_y_np_expanded,ort_session.get_inputs()[1].name: alpha_np}
    ort_outs = ort_session.run(None, ort_inputs)
    img_out_y = ort_outs[0]

    img_out_y_np = (img_out_y[0, 0] * 255.0).clip(0, 255).astype(np.uint8)
    # h, w = img_out_y_np.shape

    img_u_resized = cv2.resize(img_u, target_size, interpolation=cv2.INTER_LINEAR)
    img_v_resized = cv2.resize(img_v, target_size, interpolation=cv2.INTER_LINEAR)

    final_img_yuv = cv2.merge([img_out_y_np, img_u_resized, img_v_resized])
    final_img_bgr = cv2.cvtColor(final_img_yuv, cv2.COLOR_YUV2BGR)
    # ====================================================================

    # 写入 FFmpeg（自动 H.264）
    process.stdin.write(final_img_bgr.tobytes())

# 收尾
cap.release()
process.stdin.close()
process.wait()
print(f"\n✅ 完成！输出：{OUTPUT_VIDEO} (标准H.264)")