import argparse
import cv2
import numpy as np
import os
import torch
import tensorrt as trt
assert trt.__version__ == '8.6.1'
TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
import tensorrt as trt
from mdl import MDL

def main(args):
    logger = trt.Logger(trt.Logger.ERROR)
    trt.init_libnvinfer_plugins(logger, namespace="")
    video_path = args.input_dir_single
    video_org = video_path.split("/")[-1]
    video_name = video_org
    print("video_org:",video_org)
    in_yuv = ".".join(video_path.split(".")[:-1])+".yuv"
    in_mp4 = video_path
    video = cv2.VideoCapture(in_mp4)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps  = video.get(cv2.CAP_PROP_FPS)
    upsampler = RealESRGANer(scale=args.scale, model_path=args.model_path, tile=args.tile, tile_pad=args.tile_pad, pre_pad=args.pre_pad, network=args.network)
    
    os.makedirs('{}/'.format(args.output_dir), exist_ok=True)
    
    cmd = 'ffmpeg -i {} -vsync 0 -pix_fmt yuv420p  -y {}'.format(video_path, in_yuv)

    if not os.path.exists(in_yuv):
        print(cmd)
        os.system(cmd)

    
    # out_yuv = os.path.join(args.output_dir,".".join(video_name.split(".")[:-1])+"_{}.yuv".format(iteration))
    out_yuv = os.path.join(args.output_dir,".".join(video_name.split(".")[:-1])+".yuv")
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
        frames = frames.reshape(-1, 1,height, width)  # (-1, 1,height, width) 适应多帧形状
        pad_height = (16 - frames.shape[-2] % 16) % 16
        pad_width = (16 - frames.shape[-1] % 16) % 16
        if pad_height > 0 or pad_width > 0:
            frames = np.pad(frames, ((0, 0), (0, 0), (0, pad_height), (0, pad_width)), mode='constant')
        frames = frames / 255.0  # 归一化
  
        upsampler.pre_process(frames)
        
        output_img = upsampler.process()

        output_img = torch.tensor(output_img)
        output_img = output_img.data.float().cpu().clamp_(0, 1).numpy()
       
        output_img = np.squeeze(output_img)
      
        if pad_height > 0 or pad_width > 0:
            if len(output_img.shape)==3:
                output_img = output_img[:, :height, :width]  # 使用原始尺寸去掉 padding
            if len(output_img.shape)==2:
                output_img = output_img[:height, :width]

            
        
        
        Yd = (output_img * 255.0).round().astype(np.uint8)
        if len(Yd.shape)==3:
            # for i in range(Yd.shape[0]):
            for i in range(len(frame_batch_ori)):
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
    
    out_mp4 = out_yuv.replace(".yuv",".mp4")
    command = 'ffmpeg -s {}x{} -r:v {} -i {}  -bufsize:v 6000000 -codec:v libs265 -color_primaries:v bt709 -color_range:v tv -color_trc:v bt709 -colorspace:v bt709 -crf:v 24 -enc_time_base:v 1/15360 -g:v 250 -maxrate:v 4000000 -pix_fmt:v yuv420p -preset:v veryslow -r:v {} -s265-params:v pools=4:limit-refs=0:b-adapt=3:bframes=15:psnr=1:ssim=1:cbqpoffs=-1:crqpoffs=-1:aq-mode=1:aq-strength=1.1:tune-ssim=1:dynamic-crf=1:dcrf-usecrf=1:roi=1.25:roi-det-size=320:roi-det-freq=3:roi-model-path=/opt/transfix/s265-2.0.1/lib64/faceROI-model.mnn:jnd=0.7:info=0 -tag:v hvc1 -threads:v 3 -tune:v ssim -vsync:v passthrough -movflags +faststart -map_metadata -1 -bitexact -f mp4 {}'.format(width, height, fps, out_yuv, fps, out_mp4)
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
        self.alpha = 1
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    def pre_process(self, img):
        img = torch.from_numpy(img).float()
        self.img = img.to(self.device)
    def process(self):
        batch_size = 1
        # 获取输入图像的尺寸
        _, _, height, width = self.img.shape
        
        # 根据图像的尺寸选择相应的 trt 模型
        if height <= 1280 and width <= 1280:
            engine_path = "/home/admin/tianlang/TensorRT-8.6.1.6/bin/repairsr_1280x1280_t4.trtmodel"
            height_max = 1280 
            width_max = 1280
        elif height <= 1920 and width <= 1920:
            engine_path = "/home/admin/tianlang/TensorRT-8.6.1.6/bin/repairsr_1920x1920_t4.trtmodel"
            height_max = 1920 
            width_max = 1920
        elif height <= 2560 and width <= 2560:
            engine_path = "/home/admin/tianlang/TensorRT-8.6.1.6/bin/repairsr_2560x2560_t4.trtmodel"
            height_max = 2560 
            width_max = 2560
        else:
            raise ValueError("Unsupported image dimensions: {}x{}".format(height, width))
        
        max_shapes = [
            # 输入shape
            (batch_size, 1, height_max, width_max),
            (batch_size, 1),     #   alpha
            # 输出shape
            (batch_size, 1, height_max, width_max)
        ]
        alpha = torch.ones((batch_size, 1), dtype=torch.float32) * self.alpha
        inputs_np = [
        self.img.detach().cpu().numpy(),
        alpha.detach().cpu().numpy()
        ]
        model = MDL(engine_path, profiles_max_shapes=max_shapes)
        self.output = model(inputs_np)
        return self.output[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, default='/home/admin/tianlang/TensorRT-8.6.1.6/bin/1080p', help='Input image or folder')
    parser.add_argument('--model_path',type=str,default='/mnt/nfs0/wuchengbin/xuqian/net_g_70000.pth',help='Path to the pre-trained model')
    parser.add_argument('--scale', type=int, default=4, help='Upsample scale factor')
    parser.add_argument('--suffix', type=str, default='out', help='Suffix of the restored image')
    parser.add_argument('--tile', type=int, default=0, help='Tile size, 0 for no tile during testing')
    parser.add_argument('--tile_pad', type=int, default=10, help='Tile padding')
    parser.add_argument('--pre_pad', type=int, default=0, help='Pre padding size at each border')
    parser.add_argument('--output_dir',type=str,default='/home/admin/tianlang/TensorRT-8.6.1.6/bin/result')
    parser.add_argument('--network',type=str,default='RDN_483')
    args = parser.parse_args([])

    for video in os.listdir(args.input_dir):
        args.input_dir_single = os.path.join(args.input_dir,video)
        if  args.input_dir_single [-4:]=='.mp4':
            main(args)