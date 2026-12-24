import os
import glob
import cv2
import numpy as np
import torch
import time
import random
import itertools
from rdn_483 import RDN
# 配置
input_root = '/mnt/workspace/tianlang/VQA_pytorch/VideoLQ/VideoLQ/'
output_root = '/mnt/workspace/tianlang/VQA_pytorch/VideoLQ_gan_sr_v1'
weight_path = '/mnt/workspace/tianlang/ku+/智美code_模型/tblive/train_RDN483-bm2_Distillation_INPUT_pro_noVC_mae1k_edge1w_perc0_onlyText_0315_100000.pth'
sr_scale = 2

# 加载模型
model = RDN(channel=1, growth_rate=48, rdb_number=3)  # detail
loadnet = torch.load(weight_path)
keyname = "params_ema" if "params_ema" in loadnet else "params"
weight = loadnet[keyname]
model.load_state_dict(weight, strict=True)
model.eval()
model.cuda()
alpha = np.ones((1, 1), dtype='float32') * 1
small_size = False
# 遍历所有子文件夹及图片
for root, dirs, files in os.walk(input_root):
    # 只处理png文件
    png_files = [f for f in files if f.lower().endswith('.png')]
    if not png_files:
        continue
    rel_dir = os.path.relpath(root, input_root)  # 相对路径
    output_dir = os.path.join(output_root, rel_dir)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # 可选：乱序
    png_files = sorted(png_files)
    random.seed(0)
    random.shuffle(png_files)

    for fname in png_files:
        img_path = os.path.join(root, fname)
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if small_size:
            img = cv2.resize(img,(720,1280))
        if img is None:
            print(f"Could not read image: {img_path}. Skipping.")
            continue
        img_name = os.path.splitext(fname)[0]
        h, w = img.shape[:2]
        c = img.shape[2] if len(img.shape) == 3 else 1
        if c == 4:
            bgr = img[:, :, :3]
            alpha_channel = img[:, :, 3]
        elif c == 3:
            bgr = img
            alpha_channel = None
        else:
            print(f"Unsupported channel count: {c}. Skipping.")
            continue

        # img = cv2.resize(img,(int(w * sr_scale),int(h * sr_scale)),interpolation=cv2.INTER_LINEAR)
        img_ = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)
        inp_y = img_[:, :, :1]
        inp_y = inp_y.reshape(1, 1, inp_y.shape[0], inp_y.shape[1])
        inp_y = np.float32(inp_y / 255.0)
        inp_y = torch.from_numpy(inp_y).cuda()
        alpha_ = torch.from_numpy(alpha).cuda()
        start_time = time.time()
        out1 = model(inp_y, alpha_)
        out1 = out1.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        img_[:, :, 0] = (out1 * 255.0).round().astype(np.uint8)

        output_img = cv2.cvtColor(img_, cv2.COLOR_YUV2RGB)
        if alpha_channel is not None:
            if alpha_channel.shape != output_img.shape[:2]:
                alpha_channel = cv2.resize(alpha_channel, (output_img.shape[1], output_img.shape[0]), interpolation=cv2.INTER_NEAREST)
            output_img = np.dstack((output_img, alpha_channel))
        output_path = os.path.join(output_dir, f'{img_name}.png')
        # 注意：如果是4通道，cv2.imwrite可直接写入
        if output_img.shape[2] == 4:
            cv2.imwrite(output_path, cv2.cvtColor(output_img, cv2.COLOR_RGBA2BGRA))
        else:
            cv2.imwrite(output_path, cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR))
        print(f'Saved: {output_path}')