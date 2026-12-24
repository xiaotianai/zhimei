import argparse
import cv2
import glob
import numpy as np
import os
import torch
from torch.nn import functional as F
from collections import OrderedDict 
from rdn_483 import RDN as RDN   ## 智美1.3 detail
import torch.nn as nn
import torch.nn.init as init
import math
import sys
# from rdn483_arch  import *
# from basicsr.archs.unet_arch import UNetVEAlqv13_w2d_np
from path import Path
import subprocess

def get_resolution(video_path):
    """获取视频分辨率（宽，高）"""
    cmd = [
        '/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height',
        '-of', 'csv=s=x:p=0', video_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    w, h = result.stdout.strip().split('x')
    return int(w), int(h)

def main(args):
    video_path = args.input_dir_single
    sr_video_path = args.sr_dir_single
    sr_width, sr_height = get_resolution(sr_video_path)
    
    video_org = video_path.split("/")[-1]
    video_name = video_org
    print("video_org:",video_org)
    
    # 创建输出文件夹结构
    relative_path = os.path.relpath(video_path, args.input_dir)
    output_video_path = os.path.join(args.output_dir, relative_path)
    output_dir = os.path.dirname(output_video_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # 临时上采样后的视频路径
    upscaled_video_path = os.path.join(output_dir, "upscaled_" + video_org)
    
    # 使用FFmpeg进行1.5倍上采样
    cmd_upscale = f'/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg -i {video_path} -vf "scale={sr_width}:{sr_height}" -c:v libx264 -preset slow -crf 20 -y {upscaled_video_path}'
    print(cmd_upscale)
    os.system(cmd_upscale)
    
    # 读取上采样后的视频
    video = cv2.VideoCapture(upscaled_video_path)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_ori = video.get(cv2.CAP_PROP_FPS)
    
    upsampler = RealESRGANer(scale=args.scale, model_path=args.model_path, tile=args.tile, tile_pad=args.tile_pad, pre_pad=args.pre_pad, network=args.network)
    
    in_yuv = ".".join(upscaled_video_path.split(".")[:-1])+".yuv"
    cmd = f'/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg -i {upscaled_video_path} -vsync 0 -pix_fmt yuv420p -y {in_yuv}'
    
    if not os.path.exists(in_yuv):
        print(cmd)
        os.system(cmd)
    
    out_yuv = os.path.join(output_dir, ".".join(video_name.split(".")[:-1])+".yuv")
    f = open(in_yuv, 'rb')
    f_out = open(out_yuv, 'wb')
    num_bytes_frame = int(width * height * 3 / 2)
    Y_bytes_frame = width * height
    U_bytes_frame = int(width * height * 5 / 4)
    V_bytes_frame = int(width * height * 3 / 2)
    count=0

    num_frames = 1 #deal 
    while True:
        frame_batch_y=[]
        frame_batch_ori=[]
        for _ in range(num_frames):
            frame = f.read(num_bytes_frame)
            if len(frame) == 0:
                break
            y_channel = frame[:width * height]
            frame_batch_y.append(y_channel)
            frame_batch_ori.append(np.frombuffer(frame, dtype=np.uint8))
    
        if not frame_batch_ori:  # 如果没有更多帧，退出循环
            break
       
        frames = np.frombuffer(b''.join(frame_batch_y), dtype=np.uint8)
        frames = frames.reshape(-1, 1, height, width)  # (-1, 1,height, width) 适应多帧形状
        pad_height = (4 - frames.shape[2] % 4) % 4
        pad_width = (4 - frames.shape[3] % 4) % 4
        if pad_height > 0 or pad_width > 0:
            frames = np.pad(frames, ((0, 0), (0, 0), (0, pad_height), (0, pad_width)), mode='constant')
        frames = frames / 255.0  # 归一化
        frames_pad = frames

        upsampler.pre_process(frames_pad)
        if args.tile:
            upsampler.tile_process()
        else:
            upsampler.process()

        output_img = upsampler.post_process()
        output_img = output_img.data.float().cpu().clamp_(0, 1).numpy()
        output_img = (output_img * 255.0).round().astype(np.uint8)
        output_img = np.squeeze(output_img)
      
        if pad_height > 0 or pad_width > 0:
            if len(output_img.shape)==3:
                output_img = output_img[:, :height, :width]  # 使用原始尺寸去掉 padding
            if len(output_img.shape)==2:
                output_img = output_img[:height, :width]
        Yd = (output_img).round().astype(np.uint8)
        if len(Yd.shape)==3:
            for i in range(Yd.shape[0]):
                a = frame_batch_ori[i].copy()  # 确保使用的是对应帧
                a[:Y_bytes_frame] = Yd[i].reshape(-1)
                f_out.write(a.tobytes())
        else:
            Yd=np.expand_dims(Yd,axis=0)
            for i in range(Yd.shape[0]):
                a = frame_batch_ori[i].copy()  # 确保使用的是对应帧
                a[:Y_bytes_frame] = Yd[i].reshape(-1)
                f_out.write(a.tobytes())

    f.close()
    f_out.close()
    os.system("rm -f {}".format(in_yuv))
    crf = 20

    fps = fps_ori
    command = f'/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg -f rawvideo -vcodec rawvideo -s {width}x{height} -r {fps} -pix_fmt yuv420p -i {out_yuv} -i {upscaled_video_path} -c:v libx264 -preset slow -crf:v {crf} -c:a copy -map 0:v:0 -map 1:a:0? -shortest {output_video_path} -y'
    os.system(command)
    print(command)
    os.system("rm -f {}".format(out_yuv))
    os.system("rm -f {}".format(upscaled_video_path))

class RealESRGANer():
    def __init__(self, scale, model_path, tile=0, tile_pad=10, pre_pad=10, network="RRDBNet"):
        self.scale = scale
        self.tile_size = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.mod_scale = None

        # initialize model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if network == 'RDN_483':
            model = RDN(channel=1, growth_rate=48, rdb_number=3)

        loadnet = torch.load(model_path)
        if 'params_ema' in loadnet:
            keyname = 'params_ema'
        else:
            keyname = 'params'
        model.load_state_dict(loadnet[keyname], strict=True)   
        model.eval()
        self.model = model.to(self.device)

    def pre_process(self, img):
        img = torch.from_numpy(img).float()   #  torch.Size([1, 1, 1280, 720])
        self.img = img.to(self.device)

    def process(self):
        with torch.no_grad():
            self.output = self.model(self.img, alpha=0.7)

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
                print('\tTile {}/{}'.format(tile_idx, tiles_x * tiles_y))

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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, default='/mnt/workspace/tianlang/SwiftVR-test2/generated_videos-s44-lessnoise_mnodes', help='Input image or folder')
    parser.add_argument('--sr_dir', type=str, default='/home/tianlang.12/tianlang/c500_seg4_shift12_1080p_val5/generated_videos', help='Input image or folder')
    parser.add_argument('--model_path', type=str, default='/home/tianlang.12/tianlang/智美code_模型/tblive/train_RDN483-bm2_Distillation_INPUT_pro_noVC_mae1k_edge1w_perc0_onlyText_0315_100000.pth', help='Path to the pre-trained model')
    parser.add_argument('--scale', type=int, default=1, help='Upsample scale factor')
    parser.add_argument('--suffix', type=str, default='out', help='Suffix of the restored image')
    parser.add_argument('--tile', type=int, default=0, help='Tile size, 0 for no tile during testing')
    parser.add_argument('--tile_pad', type=int, default=10, help='Tile padding')
    parser.add_argument('--pre_pad', type=int, default=0, help='Pre padding size at each border')
    parser.add_argument('--alpha_upsampler', type=str, default='realesrgan', help='The upsampler for the alpha channels. Options: realesrgan | bicubic')
    parser.add_argument('--ext', type=str, default='auto', help='Image extension. Options: auto | jpg | png, auto means using the same extension as inputs')
    parser.add_argument('--output_dir', type=str, default='/mnt/workspace/tianlang/SwiftVR-test2/generated_videos-s44-lessnoise_mnodes_gan_sr_v1')
    parser.add_argument('--network', type=str, default='RDN_483')
    args = parser.parse_args()

    # 递归遍历输入文件夹
    for root, dirs, files in os.walk(args.input_dir):
        for file in files:
            if file.endswith('.mp4') or file.endswith('.mov'):
                input_path = os.path.join(root, file)
                sr_path = os.path.join(args.sr_dir, file)
                if not os.path.exists(sr_path):
                    print(f"{file} 在 sr_dir 中不存在，跳过。")
                    continue
                args.input_dir_single = input_path
                args.sr_dir_single = sr_path
                print(args.input_dir_single)
                print(args.sr_dir_single)
                main(args)