import cv2
import numpy as np
import onnxruntime
import os

# ======================
# 配置参数
# ======================
MODEL_PATH = "tblive/onnx/sr_1.1.onnx"   # # sr_1.0  是2倍超分   sr_1.1是 1.5倍超分
INPUT_VIDEO = "input/1.mp4"                 # 输入视频
OUTPUT_VIDEO = "input/2.mp4"           # 输出超分视频
FPS = 25                                 # 输出视频帧率（建议和原视频一致）

# ======================
# 加载 ONNX 模型
# ======================
providers = [
    'CUDAExecutionProvider',   # 优先用 GPU
]
ort_session = onnxruntime.InferenceSession(
    MODEL_PATH,
    providers=providers
)

# 查看是否成功使用 GPU
print("✅ 模型运行设备：", ort_session.get_providers())

# ======================
# 打开视频
# ======================
cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    print("无法打开视频！")
    exit()

# 获取原视频信息
original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"原视频尺寸：{original_width}x{original_height}, 总帧数：{total_frames}")

# ======================
# 初始化输出视频（先占位，后面知道超分尺寸后重新创建）
# ======================
out = None

frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break  # 视频读完

    # ======================
    # 1. BGR → YUV 分离通道
    # ======================
    bgr_yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    img_y, img_u, img_v = cv2.split(bgr_yuv)

    # ======================
    # 2. Y 通道超分处理
    # ======================
    img_y_np = img_y.astype(np.float32) / 255.0
    img_y_np_expanded = np.expand_dims(np.expand_dims(img_y_np, axis=0), axis=0)

    ort_inputs = {ort_session.get_inputs()[0].name: img_y_np_expanded}
    ort_outs = ort_session.run(None, ort_inputs)
    img_out_y = ort_outs[0]

    # 反归一化
    img_out_y_np = (img_out_y[0, 0] * 255.0).clip(0, 255).astype(np.uint8)

    # ======================
    # 3. UV 缩放到超分后的尺寸
    # ======================
    h, w = img_out_y_np.shape[:2]
    img_u_resized = cv2.resize(img_u, (w, h), interpolation=cv2.INTER_LINEAR)
    img_v_resized = cv2.resize(img_v, (w, h), interpolation=cv2.INTER_LINEAR)

    # ======================
    # 4. 合并 YUV → BGR
    # ======================
    final_img_yuv = cv2.merge([img_out_y_np, img_u_resized, img_v_resized])
    final_img_bgr = cv2.cvtColor(final_img_yuv, cv2.COLOR_YUV2BGR)

    # ======================
    # 5. 第一次运行：初始化视频写入器
    # ======================
    if out is None:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, FPS, (w, h))
        print(f"输出视频尺寸：{w}x{h}")

    # ======================
    # 6. 写入帧
    # ======================
    out.write(final_img_bgr)

    frame_idx += 1
    if frame_idx % 10 == 0:
        print(f"处理进度：{frame_idx}/{total_frames} 帧")

# ======================
# 释放资源
# ======================
cap.release()
if out is not None:
    out.release()
# cv2.destroyAllWindows()

print(f"\n处理完成！输出视频：{OUTPUT_VIDEO}")