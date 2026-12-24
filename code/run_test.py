import cv2
import numpy as np
import cv2
import glob
import math
import numpy as np
import os
import torch
from path import Path
from torch.nn import functional as F
from collections import OrderedDict


from torch.nn import functional as F
from collections import OrderedDict 
import sys

# from basicsr.archs.unet_arch import UNetVEAlqv13_w2d_np
from basicsr.archs.rdn483_arch import RDN
from path import Path

# 假设你有一个深度学习模型来增强 Y 通道
# 这里我们使用一个简单的函数来模拟这个过程

class RealESRGANer():

    def __init__(self, scale, model_path, tile=0, tile_pad=10, pre_pad=10, network="RDN_483"):
        self.scale = scale
        self.tile_size = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.mod_scale = None

        # initialize model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if network == 'RDN_483':
            model = RDN(channel=1,growth_rate=48,rdb_number=3)
            # model = RDN(1,48,3)
            # model = RDN_ps2(channel=1,growth_rate=48,rdb_number=3)
            # state_dict = torch.load("model/zhimei_pro_video_enhance_model.pth").get('params_ema')
            # model = UNetVEAlqv13_w2d_np(num_in_ch=1, ngf=8) 
            # model = BasicVSRPlusPlus_each(mid_channels=32, num_blocks=16)
            # model = BasicVSRPlusPlus(mid_channels=32, num_blocks=10)
            # model = BasicVSRPlusPlus(mid_channels=24, num_blocks=10)
            
            # model = BasicVSRPlusPlus(mid_channels=128, num_blocks=25)
            # model.load_state_dict(torch.load(args.model_path)['params'], strict=True)
        loadnet = torch.load(model_path)
        if 'params_ema' in loadnet:
            keyname = 'params_ema'
        else:
            keyname = 'params'
        model.load_state_dict(loadnet[keyname], strict=True)   
        model.eval()
        self.model = model.to(self.device)

    def pre_process(self, img):
        # img = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
        img = torch.from_numpy(img).float()
        self.img = img.to(self.device)

    def process(self):
        #try:
            # inference
        with torch.no_grad():
            
            self.output = self.model(self.img,alpha=1)           

    def tile_process(self):
        """Modified from: https://github.com/ata4/esrgan-launcher
        """
        batch, channel, height, width = self.img.shape
        output_height = height * self.scale
        output_width = width * self.scale
        output_shape = (batch, channel, output_height, output_width)

        # start with black image
        self.output = self.img.new_zeros(output_shape)
        tiles_x = math.ceil(width / self.tile_size)
        tiles_y = math.ceil(height / self.tile_size)

        # loop over all tiles
        for y in range(tiles_y):
            for x in range(tiles_x):
                # extract tile from input image
                ofs_x = x * self.tile_size
                ofs_y = y * self.tile_size
                # input tile area on total image
                input_start_x = ofs_x
                input_end_x = min(ofs_x + self.tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + self.tile_size, height)

                # input tile area on total image with padding
                input_start_x_pad = max(input_start_x - self.tile_pad, 0)
                input_end_x_pad = min(input_end_x + self.tile_pad, width)
                input_start_y_pad = max(input_start_y - self.tile_pad, 0)
                input_end_y_pad = min(input_end_y + self.tile_pad, height)

                # input tile dimensions
                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y
                tile_idx = y * tiles_x + x + 1
                input_tile = self.img[:, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad]

                # upscale tile
                try:
                    with torch.no_grad():
                        output_tile = self.model(input_tile)
                except Exception as error:
                    print('Error', error)
                print('\tTile {}/{}'.format(tile_idx,tiles_x * tiles_y))

                # output tile area on total image
                output_start_x = input_start_x * self.scale
                output_end_x = input_end_x * self.scale
                output_start_y = input_start_y * self.scale
                output_end_y = input_end_y * self.scale

                # output tile area without padding
                output_start_x_tile = (input_start_x - input_start_x_pad) * self.scale
                output_end_x_tile = output_start_x_tile + input_tile_width * self.scale
                output_start_y_tile = (input_start_y - input_start_y_pad) * self.scale
                output_end_y_tile = output_start_y_tile + input_tile_height * self.scale

                # put tile into output image
                self.output[:, :, output_start_y:output_end_y,
                            output_start_x:output_end_x] = output_tile[:, :, output_start_y_tile:output_end_y_tile,
                                                                       output_start_x_tile:output_end_x_tile]

    def post_process(self):
        # remove extra pad
        if self.mod_scale is not None:
            _, _, h, w = self.output.size()
            self.output = self.output[:, :, 0:h - self.mod_pad_h * self.scale, 0:w - self.mod_pad_w * self.scale]
        # remove prepad
        if self.pre_pad != 0:
            _, _, h, w = self.output.size()
            self.output = self.output[:, :, 0:h - self.pre_pad * self.scale, 0:w - self.pre_pad * self.scale]
        return self.output

def enhance_y_channel(y_channel):
    # 这里应该是你的深度学习模型的推理代码
    
    upsampler = RealESRGANer(scale = 1, model_path='/home/tianlang.12/tianlang/智美code_模型/tblive/tblive1.0_500.pth', tile=0, tile_pad=0, pre_pad=0, network='RDN_483')
    upsampler.pre_process(y_channel)
    upsampler.process()
    output_img = upsampler.post_process()
    output_img = output_img.data.float().cpu().clamp_(0, 255).numpy()
    output_img = np.squeeze(output_img)
    output_img = (output_img).round().astype(np.uint8)
    # 目前只是一个简单的亮度增强示例
    return output_img

def process_video(input_video_path, output_video_path):
    # 打开输入视频
    cap = cv2.VideoCapture(input_video_path)

    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 定义输出视频
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 或者 'XVID', 'X264', 等
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 转换为 YUV 色彩空间
        yuv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        y_channel, u_channel, v_channel = cv2.split(yuv_frame)

        # 增强 Y 通道
        y_channel = y_channel.reshape(-1, 1,height, width)
        y_enhanced = enhance_y_channel(y_channel)

        # 合并增强后的 Y 通道和原始的 U、V 通道
        yuv_enhanced = cv2.merge([y_enhanced, u_channel, v_channel])

        # 转换回 BGR 色彩空间
        result_frame = cv2.cvtColor(yuv_enhanced, cv2.COLOR_YUV2BGR)

        # 写入输出视频
        out.write(result_frame)

    # 释放资源
    cap.release()
    out.release()

# 使用示例
input_video_path = '/home/tianlang.12/tianlang/00003.mp4'
output_video_path = 'output.mp4'
process_video(input_video_path, output_video_path)