import argparse
import cv2
import glob
import math
import numpy as np
import os
import torch
from path import Path
from torch.nn import functional as F
from collections import OrderedDict 
import time



from torch.nn import functional as F
from collections import OrderedDict 
import sys
# from rdn483_arch  import *
# from basicsr.archs.unet_arch import UNetVEAlqv13_w2d_np
from path import Path
sys.path.append('basicsr') 
from basicsr.archs.basicvsrpp_arch import BasicVSRPlusPlus




def main(args):

    video_path = args.input_dir_single
    video_org = video_path.split("/")[-1]
    video_name = video_org
    print("video_org:",video_org)
    in_yuv = ".".join(video_path.split(".")[:-1])+".yuv"
    in_mp4 = video_path
    
    video = cv2.VideoCapture(in_mp4)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_ori  = video.get(cv2.CAP_PROP_FPS)
    
    sr_w = width * args.scale
    sr_h = height * args.scale


    upsampler = RealESRGANer(scale=args.scale, model_path=args.model_path, tile=args.tile, tile_pad=args.tile_pad, pre_pad=args.pre_pad, network=args.network)
           
   
       
    os.makedirs('{}/'.format(args.output_dir), exist_ok=True)
    
    # cmd = '/usr/local/bin/ffmpeg -i {} -vsync 0 -pix_fmt yuv420p  -y {}'.format(video_path, in_yuv)
    cmd = '/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg  -i {} -vsync 0   -pix_fmt yuv420p  -y {}'.format(video_path, in_yuv)
 
    if not os.path.exists(in_yuv):
        print(cmd)
        os.system(cmd)

    iteration = args.model_path.split("_")[-1].split(".")[0]
    
    # out_yuv = os.path.join(args.output_dir,".".join(video_name.split(".")[:-1])+"_{}.yuv".format(iteration))
    out_yuv = os.path.join(args.output_dir,".".join(video_name.split(".")[:-1])+".yuv")
    f = open(in_yuv, 'rb')
    f_out = open(out_yuv, 'wb')
    num_bytes_frame = int(width * height * 3 / 2)
    Y_bytes_frame = width * height
    Y_bytes_sr = sr_w * sr_h    #  新增
    U_bytes_frame = int(width * height * 5 / 4)
    V_bytes_frame = int(width * height * 3 / 2)
    count=0

    num_frames = 5 #deal 
    while True:
        frame_batch_y=[]
        frame_batch_ori=[]
        for _ in range(num_frames):
         
            frame = f.read(num_bytes_frame)
            if len(frame) == 0:
                break
            y_channel = frame[:width * height]
            # print(y_channel.shape)
            frame_batch_y.append(y_channel)
            frame_batch_ori.append(np.frombuffer(frame, dtype=np.uint8))
    
        if not frame_batch_ori:  # 如果没有更多帧，退出循环
            break
       
        frames = np.frombuffer(b''.join(frame_batch_y), dtype=np.uint8)
        frames = frames.reshape(-1, 1,height, width)  # (-1, 1,height, width) 适应多帧形状
        

        pad_height = (4 - frames.shape[2] % 4) % 4
        pad_width = (4 - frames.shape[3] % 4) % 4
        if pad_height > 0 or pad_width > 0:
            frames = np.pad(frames, ((0, 0), (0, 0), (0, pad_height), (0, pad_width)), mode='constant')
        
        frames = frames / 255.0  # 归一化

        # #####
        # frames_pad = np.concatenate((frames[0][None], frames, frames[-1][None]), axis=0)
        # frames_pad = frames
        # print(frames.shape)
  
        upsampler.pre_process(frames)
        if args.tile:
            upsampler.tile_process()
        else:
            upsampler.process()

        output_img = upsampler.post_process()
        output_img = output_img.data.float().cpu().clamp_(0, 1).numpy()
       
        output_img = np.squeeze(output_img)

        ######
        # output_img = output_img[1:-1]
      
        if pad_height > 0 or pad_width > 0:
            if len(output_img.shape)==3:
                output_img = output_img[:, :height, :width]  # 使用原始尺寸去掉 padding
            if len(output_img.shape)==2:
                output_img = output_img[:height, :width]

        Yd = (output_img * 255.0).round().astype(np.uint8)
        # output_img = output_img - np.mean(output_img) + np.mean(frames)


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
    

    
    crf=19
    if fps_ori > 55:
        fps_ori = 60
        fps = 30
    elif fps_ori>30 and fps_ori <= 55:
        fps = 30
    else:
        fps = fps_ori
    # command =  'ffmpeg  -f rawvideo -s {}x{} -pix_fmt yuv420p -r:v {:.3f} -i {} -codec:v libx264 -color_primaries:v bt709 -color_range:v tv -color_trc:v bt709 -colorspace:v bt709 -crf:v {:.2f} -g:v 250 -pix_fmt:v yuv420p -preset:v veryslow -r:v {:.3f} -tag:v hvc1 -threads:v 3 -tune:v ssim -vsync:v vfr -ac:a 2 -ar:a 44100 -b:a 128000 -codec:a libfdk_aac -movflags +faststart -map_metadata -1 -bitexact -f mp4 -y {}'.format(width, height, fps_ori, out_yuv, crf, fps, out_yuv.replace(".yuv",".mp4"))
    command =  '/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg -f rawvideo -pixel_format yuv420p -video_size {}x{} -i {} -vf format=rgb24 -c:v libx264 -crf:v {:.2f} -pix_fmt yuv420p -r:v {:.3f} -f mp4 -y {}'.format(width, height, out_yuv, crf, fps, out_yuv.replace(".yuv",".mp4"))
    os.system(command)
    print(command)
    os.system("rm -f {}".format(out_yuv))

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
            # model = RDN(channel=1,growth_rate=48,rdb_number=3)
            # model = RDN(1,48,3)
            # model = RDN_ps2(channel=1,growth_rate=48,rdb_number=3)
            # state_dict = torch.load("model/zhimei_pro_video_enhance_model.pth").get('params_ema')
            # model = UNetVEAlqv13_w2d_np(num_in_ch=1, ngf=8)
            # model = BasicVSRPlusPlus_each(mid_channels=32, num_blocks=16, spynet_path='/home/tianlang.12/tianlang/智美code_模型/spynet_sintel_final-3d2a1287.pth')
            model = BasicVSRPlusPlus(mid_channels=32, num_blocks=16, spynet_path = '/home/tianlang.12/tianlang/智美code_模型/spynet_sintel_final-3d2a1287.pth')
            # model = BasicVSRPlusPlus(mid_channels=128, num_blocks=25)
            # model.load_state_dict(torch.load(args.model_path)['params'], strict=True)
        loadnet = torch.load(model_path)
        if 'params_ema' in loadnet:
            keyname = 'params_ema'
        else:
            keyname = 'params'
        model.load_state_dict(loadnet[keyname], strict=True)   
        # model.load_state_dict(loadnet, strict=True)

        model.eval()
        self.model = model.to(self.device)

    def pre_process(self, img):
        # img = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
        img = torch.from_numpy(img).float()
        self.img = img.unsqueeze(0).to(self.device)

        # # pre_pad
        # if self.pre_pad != 0:
        #     self.img = F.pad(self.img, (0, self.pre_pad, 0, self.pre_pad), 'reflect')
        # # mod pad
        # if self.scale == 2:
        #     self.mod_scale = 2
        # elif self.scale == 1:
        #     self.mod_scale = 4
        # if self.mod_scale is not None:
        #     self.mod_pad_h, self.mod_pad_w = 0, 0
        #     _, _, h, w = self.img.size()
        #     if (h % self.mod_scale != 0):
        #         self.mod_pad_h = (self.mod_scale - h % self.mod_scale)
        #     if (w % self.mod_scale != 0):
        #         self.mod_pad_w = (self.mod_scale - w % self.mod_scale)
        #     self.img = F.pad(self.img, (0, self.mod_pad_w, 0, self.mod_pad_h), 'reflect')

    def process(self):

        with torch.no_grad():
            start_time = time.time()
            print('self.img',self.img.shape)
            self.output = self.model(self.img[:,0,:,:,:],)
            print('单帧耗时',time.time()- start_time)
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, default='/home/tianlang.12/tianlang/智美code_模型/input', help='Input image or folder')
    # parser.add_argument('--model_path',type=str,default='net_g_70000.pth',help='Path to the pre-trained model')
    parser.add_argument('--model_path',type=str,default='shixu.pth',help='Path to the pre-trained model')
    # parser.add_argument('--model_path',type=str,default='/mnt/vdb/ziqian/code/sharp_enhance/BasicSR/BasicSR-master/experiments/2K_mp4_ori_2_to_1080p_text_qp_0_boder_crf_27_40_gblur_png_rgb_100_yuv-G_more/train_BasicVSRPP_REDS/models/net_g_10000.pth',help='Path to the pre-trained model')
    parser.add_argument('--scale', type=int, default=2, help='Upsample scale factor')
    parser.add_argument('--suffix', type=str, default='out', help='Suffix of the restored image')
    parser.add_argument('--tile', type=int, default=0, help='Tile size, 0 for no tile during testing')
    parser.add_argument('--tile_pad', type=int, default=10, help='Tile padding')
    parser.add_argument('--pre_pad', type=int, default=0, help='Pre padding size at each border')
    parser.add_argument('--alpha_upsampler',type=str,default='realesrgan',help='The upsampler for the alpha channels. Options: realesrgan | bicubic')
    parser.add_argument('--ext',type=str,default='auto',help='Image extension. Options: auto | jpg | png, auto means using the same extension as inputs')
    parser.add_argument('--output_dir',type=str,default='yuv_result1')
    parser.add_argument('--network',type=str,default='RDN_483')
    args = parser.parse_args()

    for video in os.listdir(args.input_dir):
        args.input_dir_single = os.path.join(args.input_dir,video)
        if  args.input_dir_single [-4:]=='.mp4':
            main(args)

    # for video_folder in os.listdir(args.input_dir):
    #     video_path=os.path.join(args.input_dir,video_folder)
    #     for video_name in os.listdir(video_path):
    #         args.input_dir_single = os.path.join(video_path,video_name)
    #         if  args.input_dir_single [-4:]=='.mp4':
    #             main(args)



# CUDA_VISIBLE_DEVICES=3 python inference_realesrgan_y2.py --network RDN_483 --model_path /mnt/vdb/jiahui/gitlab/VideoRestoration/weights/for_live/tblive1.0_500.pth --input /mnt/vdb/jiahui/gitlab/utils/1079057664_459303830721_37daca443d328bd4563cdfaaad233960_1_8_windows.mp4 --scale 1 --output_dir /mnt/vdb/jiahui/gitlab/utils/