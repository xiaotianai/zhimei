import cv2
import numpy as np
import onnxruntime

# 加载模型
ort_session = onnxruntime.InferenceSession("tblive/onnx/sr_1.0.onnx")   # sr_1.0  是2倍超分   sr_1.1是 1.5倍超分
# 🚨 新增：打印模型所有输入，看结果！
input_info = ort_session.get_inputs()
# # 读取图片
img = cv2.imread("test.png", cv2.IMREAD_UNCHANGED)
# 将BGR转换为YUV
bgr_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
img_y, img_u, img_v = cv2.split(bgr_yuv)

# 将Y通道转换为NumPy数组
img_y_np = img_y.astype(np.float32) / 255.0  # 归一化到[0, 1]范围
img_y_np_expanded = np.expand_dims(np.expand_dims(img_y_np, axis=0), axis=0)

alpha_value = 1.0  
alpha_np = np.array([[alpha_value]], dtype=np.float32)  # 形状 [1,1]

ort_inputs = {ort_session.get_inputs()[0].name: img_y_np_expanded}

# 运行模型
ort_outs = ort_session.run(None, ort_inputs)
img_out_y = ort_outs[0]

# 将输出数组反归一化
img_out_y_np = (img_out_y[0, 0] * 255.0).clip(0, 255).astype(np.uint8)
# 1. 获取 Y 通道的尺寸（目标尺寸）
h, w = img_out_y_np.shape[:2]
# 2. 把 U、V 通道 缩放到和 Y 一样大小（必须！）
img_u_resized = cv2.resize(img_u, (w, h), interpolation=cv2.INTER_LINEAR)
img_v_resized = cv2.resize(img_v, (w, h), interpolation=cv2.INTER_LINEAR)
# 合并YUV通道
final_img_yuv = cv2.merge([img_out_y_np, img_u_resized, img_v_resized])

# 将YUV转换回BGR
final_img_bgr = cv2.cvtColor(final_img_yuv, cv2.COLOR_YUV2BGR)


# 保存结果
cv2.imwrite("result.png", final_img_bgr)