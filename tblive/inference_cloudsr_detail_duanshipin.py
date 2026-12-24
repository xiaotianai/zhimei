import argparse
import glob
import time
import os
import os.path as osp
import torch
import logging
import ffmpeg
import cv2
import json
import subprocess
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s", datefmt="%m/%d/%Y %H:%M:%S", level=logging.INFO)
from rdn_483 import RDN as RDN   ## 智美1.3 detail


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(mid_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class TripleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 3"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.triple_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(mid_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )

    def forward(self, x):
        return self.triple_conv(x)

class DownConv(nn.Module):
    """Downscaling with avgpool then double/triple conv"""

    def __init__(self, in_channels, out_channels, num_conv=2):
        super().__init__()
        if num_conv == 2:
            self.pool_conv = nn.Sequential(
                nn.AvgPool2d(2),
                DoubleConv(in_channels, out_channels)
            )
        else:
            self.pool_conv = nn.Sequential(
                nn.AvgPool2d(2),
                TripleConv(in_channels, out_channels)
            )

    def forward(self, x):
        return self.pool_conv(x)

class ResnetBlock(nn.Module):
    """Define a mobile-version Resnet block"""

    def __init__(self, dim):
        super(ResnetBlock, self).__init__()

        self.conv_block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
        )
         
    def forward(self, x):
        """Forward function (with skip connections)"""
        out = x + self.conv_block(x)  # add skip connections
        return out


class UpCatConvResNet_np(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels, bilinear=False):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.Upsample(scale_factor=2, mode='nearest', align_corners=None)
            # self.up = nn.ConvTranspose2d(in_channels , in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
        
        self.resblock1 = ResnetBlock(out_channels)
        self.subpixel = nn.PixelShuffle(2)

    def interpolate(self, x):
        tensor_temp = x
        for i in range(3):
            tensor_temp = torch.cat((tensor_temp, x), 1)
        x = tensor_temp
        x = self.subpixel(x)
        return x

    def forward(self, x1, x2):
        x1 = self.interpolate(x1)

        # # input is CHW
        # diffY = x2.size()[2] - x1.size()[2]
        # diffX = x2.size()[3] - x1.size()[3]

        # x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
        #                 diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        out = self.conv(x)

        ##Resnet
        out1 = self.resblock1(out)
       
        return out1

class UNetVEAlqv13_w2d_np(nn.Module):
    """Defines a U-Net video enhancement network

    Arg:
        num_in_ch (int): Channel number of inputs. Default: 3.
        num_feat (int): Channel number of base intermediate features. Default: 64.
        skip_connection (bool): Whether to use skip connections between U-Net. Default: True.
    """

    def __init__(self, num_in_ch=3, ngf=16):
        super(UNetVEAlqv13_w2d_np, self).__init__()
        self.padder_size = 16
        self.inconv1 = DoubleConv(num_in_ch, 3*ngf)
        # downsample
        self.down0 = DownConv(3*ngf, 5*ngf)

        self.d0_resnet = nn.Sequential(
            ResnetBlock(5*ngf),
        )
        self.down1 = DownConv(5*ngf, 9*ngf)


        self.d1_resnet = nn.Sequential(
            ResnetBlock(9*ngf),
        )

        self.down2 = DownConv(9*ngf, 16*ngf)

        self.d2_resnet = nn.Sequential(
            ResnetBlock(16*ngf),
        )
        self.down3 = DownConv(16*ngf, 28*ngf, num_conv=3)

        self.d3_resnet = nn.Sequential(
            ResnetBlock(28*ngf),
        )

        #resnet_up
        self.up3_resnet = UpCatConvResNet_np(44*ngf, 16*ngf)
        self.up2_resnet = UpCatConvResNet_np(25*ngf, 9*ngf)
        self.up1_resnet = UpCatConvResNet_np(14*ngf, 5*ngf)
        self.up0_resnet = UpCatConvResNet_np(8*ngf, 3*ngf)

        # extra convolutions
        self.outconv1 = nn.Conv2d(3*ngf, num_in_ch, 3, 1, 1, bias=False)
        
        self.scale = 2 
        self.interpolate_mode = 'bilinear'


    def forward(self, x,alpha):
        
        x = F.interpolate(x, scale_factor=self.scale, mode=self.interpolate_mode)
        
        x, H, W = self.check_image_size(x)

        x0 = self.inconv1(x)
        # downsample
        x1 = self.down0(x0)  # 1/2
        x1 = self.d0_resnet(x1)
        x2 = self.down1(x1)  # 1/4
        x2 = self.d1_resnet(x2)
        x3 = self.down2(x2)  # 1/8
        x3 = self.d2_resnet(x3)
        x4 = self.down3(x3)  # 1/16
        x4 = self.d3_resnet(x4)

        x5 = self.up3_resnet(x4, x3)  # 1/8
        x5 = self.up2_resnet(x5, x2)  # 1/4
        x5 = self.up1_resnet(x5, x1)  # 1/2
        x5 = self.up0_resnet(x5, x0)  # 1
        x5 = self.outconv1(x5)
        out = x + x5
        out = (1-alpha) * x + alpha * out
        return out[..., :H, :W]

        # return out
    
    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode='reflect')
        return x, h, w


# ------------------------------------------------------ utils ------------------------------------------------------

ffmpeg_path = '/opt/transfix/ffmpeg-5.1.2.20240815/bin/ffmpeg'


def get_filename_ext(fpath):
    full_name = osp.basename(fpath)
    ext = full_name.split('.')[-1]
    fname = full_name[:-(len(ext) + 1)]
    return fname, ext

def get_video_info1(file_path):
    # 调用ffprobe并获取元数据
    command = [
        '/opt/transfix/ffmpeg-5.1.2.20240815/bin/ffprobe', '-v', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate',
        '-print_format', 'json',
        file_path
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe error: {result.stderr}")

    # 解析JSON输出
    video_info = json.loads(result.stdout)
    width = video_info['streams'][0]['width']
    height = video_info['streams'][0]['height']
    r_frame_rate = video_info['streams'][0]['r_frame_rate']

    # 计算实际帧速率
    num, den = map(int, r_frame_rate.split('/'))
    frame_rate = num / den

    return width, height, frame_rate

def get_video_info(imp4):
    try:
        info = ffmpeg.probe(imp4)
        if info['streams'][0]['codec_type'] == 'video':
            v_stream = info['streams'][0]
        else:
            v_stream = info['streams'][1]
    except:
        return None
    
    is_all_none = True
    
    # width, height
    try:
        width = int(v_stream['width'])
        height = int(v_stream['height'])
        if 'rotate' in v_stream['tags'].keys():
            rot = v_stream['tags']['rotate']
            if '90' in rot or '270' in rot:
                width, height = height, width
        is_all_none = False
    except:
        width, height = None, None
    
    # fps
    try:
        fps = v_stream['avg_frame_rate']
        if '/' in fps:
            num1 = int(fps.split('/')[0])
            num2 = int(fps.split('/')[1])
            if num2 != 0:
                fps = int(num1 / num2)
            else:
                fps = int(num1)
        else:
            fps = int(eval(fps))
        is_all_none = False
    except:
        fps = None
    
    # duration
    try:
        if 'duration' in v_stream:
            duration = float(v_stream['duration'])
        else:
            duration = float(info['format']['duration'])
        is_all_none = False
    except:
        duration = None
    
    # bit_rate
    try:
        if 'bit_rate' in v_stream:
            bit_rate = int(v_stream['bit_rate']) // 1000
        else:
            bit_rate = int(info['format']['bit_rate']) // 1000
        is_all_none = False
    except:
        bit_rate = None
        
    if is_all_none:
        return None
    else:
        return {
            'height': height,
            'width': width,
            'fps': fps,
            'duration': duration,
            'bit_rate': bit_rate,
        }


# yuv视频编码到mp4 (涵璋云端超分的编码命令)
def yuv_to_mp4_cloudsr_hanzhang(src_yuv_path, dst_mp4_dir, width, height, fps=30, crf=20, dst_name=None):
    os.makedirs(dst_mp4_dir, exist_ok=True)
    vname, _ = get_filename_ext(src_yuv_path)
    dst_mp4_path = osp.join(dst_mp4_dir, dst_name) if dst_name else osp.join(dst_mp4_dir, f'{vname}.mp4')
    
    cmd = '{} -f rawvideo -s {}x{} -pix_fmt yuv420p -r {} -i {} ' \
        '-c:v libs265 -s {}x{} -pix_fmt yuv420p -color_range 1 -colorspace bt709 -color_trc bt709 -color_primaries bt709 ' \
        '-s265-params \"limit-refs=0:b-adapt=3:bframes=15:crf={}:psnr=1:ssim=1:cbqpoffs=-1:crqpoffs=-1:aq-mode=1:aq-strength=1.1:tune-ssim=1:dynamic-crf=1:dcrf-usecrf=1:info=0:keyint=250:vbv-bufsize=6000:vbv-maxrate=4000\" ' \
        '-threads:v 4 -qmin 20 -qmax 45 -preset veryslow -c:a libfdk_aac -b:a 127.72k -ar 44100 -ac 2 -movflags +faststart ' \
        '-map_metadata -1 -loglevel warning -tune ssim -tag:v hvc1 {} -y '.format(
            ffmpeg_path, width, height, fps, src_yuv_path, width, height, crf, dst_mp4_path
        )
    os.system(cmd)
    print(f'### Process {src_yuv_path} to {dst_mp4_path} done with command: {cmd}!')
    return dst_mp4_path


# yuv视频编码到mp4 (云端超分线上的编码命令)
def yuv_to_mp4_cloudsr(src_yuv_path, dst_mp4_dir, width, height, fps=30, crf=20, dst_name=None):
    os.makedirs(dst_mp4_dir, exist_ok=True)
    vname, _ = get_filename_ext(src_yuv_path)
    dst_mp4_path = osp.join(dst_mp4_dir, dst_name) if dst_name else osp.join(dst_mp4_dir, f'{vname}.mp4')
    
    cmd = '{} -f rawvideo -s {}x{} -pix_fmt yuv420p -r {} -i {} ' \
        '-c:v libs265 -s {}x{} -pix_fmt yuv420p -color_range 1 -colorspace bt709 -color_trc bt709 -color_primaries bt709 -g:v 250 ' \
        '-s265-params \"limit-refs=0:b-adapt=0:bframes=15:crf={}:psnr=1:ssim=1:cbqpoffs=-1:crqpoffs=-1:aq-mode=1:aq-strength=1.1:tune-ssim=1:dynamic-crf=1:dcrf-usecrf=1:info=0\" ' \
        '-threads:v 4 -preset veryslow -c:a libfdk_aac -b:a 127.72k -ar 44100 -ac 2 -movflags +faststart ' \
        '-map_metadata -1 -loglevel warning -tune ssim -tag:v hvc1 {} -y '.format(
            ffmpeg_path, width, height, fps, src_yuv_path, width, height, crf, dst_mp4_path
        )
    os.system(cmd)
    print(f'### Process {src_yuv_path} to {dst_mp4_path} done with command: {cmd}!')
    return dst_mp4_path


# ------------------------------------------------------ pipeline ------------------------------------------------------


def model_forward_video_mp42yuv2mp4_y(
    model, src_mp4_path, dst_mp4_dir, dst_name=None, pre_scale=1.0, scale=1.0, size_mod=1,
    interpolate_mode='bilinear', min_max=(0, 1), crf=18, yuv2mp4_flag='cloudsr', remove_yuv=True, device='cuda'
):
    # width, height, fps
    # info = get_video_info(src_mp4_path)
    # info = get_video_info1(src_mp4_path)
    w_ori, h_ori, fps = get_video_info1(src_mp4_path)
    # h_ori, w_ori, fps = info['height'], info['width'], info['fps']
    # pre size: the size is upscaled by pre_scale, and must be divisible by size_mod
    h_pre, w_pre = int(h_ori * pre_scale), int(w_ori * pre_scale)
    h_pre, w_pre = int(int(h_pre / size_mod) * size_mod), int(int(w_pre / size_mod) * size_mod)
    # final size: in yuv420, the size must be divisible by 2
    h_fin, w_fin = int(h_pre * scale), int(w_pre * scale)
    h_fin, w_fin = int(int(h_fin / 2) * 2), int(int(w_fin / 2) * 2)
    
    # interpolate mode for cv2
    if interpolate_mode == 'area':
        interpolate_mode = cv2.INTER_AREA
    elif interpolate_mode == 'nearest':
        interpolate_mode = cv2.INTER_NEAREST
    elif interpolate_mode == 'bilinear':
        interpolate_mode = cv2.INTER_LINEAR
    elif interpolate_mode == 'bicubic':
        interpolate_mode = cv2.INTER_CUBIC
    else:
        raise NotImplementedError
    
    os.makedirs(dst_mp4_dir, exist_ok=True)
    vname, _ = get_filename_ext(src_mp4_path)
    tmp_yuv_path = osp.join(dst_mp4_dir, f'{vname}.yuv')
    
    process1 = (
        ffmpeg
            .input(src_mp4_path)
            .output('pipe:', format='rawvideo', pix_fmt='yuv420p')
            .run_async(pipe_stdout=True)
    )
    process2 = (
        ffmpeg
            .input('pipe:', format='rawvideo', pix_fmt='yuv420p', s='{}x{}'.format(w_fin, h_fin))
            .output(tmp_yuv_path, pix_fmt='yuv420p')
            .overwrite_output()
            .run_async(pipe_stdin=True)
    )
    while True:
        in_bytes = process1.stdout.read(w_ori * h_ori * 3 // 2)
        if not in_bytes:
            break
        
        img = np.frombuffer(in_bytes, np.uint8).reshape([h_ori * 3 // 2, w_ori])
        img_out = np.empty([int(h_fin * 3 // 2), w_fin], dtype=np.uint8).reshape([h_fin * 3 // 2, w_fin])
        
        # pre resize
        img_y = img[0:h_ori, 0:w_ori]  # (h_ori, w_ori), 0~255
        if h_ori != h_pre or w_ori != w_pre:
            img_y = cv2.resize(img_y, (w_pre, h_pre), interpolation=interpolate_mode)  # (h_pre, w_pre), 0~255
        
        # forward y
        img_y = torch.from_numpy(img_y).unsqueeze(0).unsqueeze(0).float().to(device)  # (1, 1, h_pre, w_pre), 0~255
        img_y = (img_y / 255.) * (min_max[1] - min_max[0]) + min_max[0]  # (1, 1, h_pre, w_pre), min~max
        img_y_out = model(img_y,1)  # forward, (1, 1, h_out, w_out), min~max
        img_y_out = img_y_out.data.squeeze(0).squeeze(0).float().detach().cpu().clamp_(0, 1).numpy()  # (h_out, w_out), min~max
        img_y_out = (img_y_out - min_max[0]) / (min_max[1] - min_max[0])  # (h_out, w_out), 0~1
        img_y_out = (img_y_out * 255.).round().astype(np.uint8)  # (h_out, w_out), 0~255
        
        # final resize
        h_out, w_out = img_y_out.shape[:2]
        if h_out != h_fin or w_out != w_fin:
            img_y_out = cv2.resize(img_y_out, (w_fin, h_fin), interpolation=interpolate_mode)

        img_out[0:h_fin, 0:w_fin] = img_y_out
        
        # upscale uv
        img_uv = img[h_ori:h_ori * 3 // 2, 0:w_ori]  # (h_ori / 2, w_ori), 0~255
        img_uv_out = cv2.resize(img_uv, (w_fin, h_fin // 2), interpolation=interpolate_mode)  # (h_fin / 2, w_fin), 0~255
        img_out[h_fin:h_fin * 3 // 2, 0:w_fin] = img_uv_out
        
        process2.stdin.write(img_out.astype(np.uint8).tobytes())
    
    process2.stdin.close()
    process1.wait()
    process2.wait()
    
    if yuv2mp4_flag == 'cloudsr':
        # yuv encoder to mp4
        dst_mp4_path = yuv_to_mp4_cloudsr(
            src_yuv_path=tmp_yuv_path, dst_mp4_dir=dst_mp4_dir,
            width=w_fin, height=h_fin, fps=fps, crf=crf, dst_name=dst_name
        )
    elif yuv2mp4_flag == 'cloudsr_hanzhang':
        # yuv encoder to mp4
        dst_mp4_path = yuv_to_mp4_cloudsr_hanzhang(
            src_yuv_path=tmp_yuv_path, dst_mp4_dir=dst_mp4_dir,
            width=w_fin, height=h_fin, fps=fps, crf=crf, dst_name=dst_name
        )
    else:
        raise NotImplementedError
    
    if osp.exists(tmp_yuv_path) and osp.exists(dst_mp4_path) and remove_yuv:
        os.remove(tmp_yuv_path)
    
    print(f'### Model forward video {src_mp4_path} to {dst_mp4_path} done!')
    return dst_mp4_path


# ------------------------------------------------------ main ------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='/mnt/nfs2/tianlang/duanshipin_copy/zhimei_pro_video_enhance_model.pth')
    parser.add_argument('--params_flag', type=str, default='params_ema')
    parser.add_argument('--input', type=str, default='/mnt/nfs2/tianlang/duanshipin_copy/fuzhuang', help='input test video folder')
    parser.add_argument('--output', type=str, default='/mnt/nfs2/tianlang/duanshipin_copy/fuzhuang_detail_duanshipin', help='output folder')
    parser.add_argument('--pre_scale', type=float, default=1.0, help='pre-scale')
    parser.add_argument('--scale', type=float, default=2.0)
    parser.add_argument('--size_mod', type=float, default=1.0)
    parser.add_argument('--crf', type=float, default=20, help='if 0, lossless')
    parser.add_argument('--interpolate_mode', type=str, default='bilinear', help='interpolate mode for resize')
    parser.add_argument('--yuv2mp4_flag', type=str, default='cloudsr', help='the yuv_to_mp4 function, optional: cloudsr/cloudsr_hanzhang')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # setup model
    model = UNetVEAlqv13_w2d_np(num_in_ch=1,ngf=8)
    # model = CloudSR(channel=1, rdn_growth_rate=48, rdn_rdb_number=3, unet_ngf=8, scale=args.scale, interpolate_mode=args.interpolate_mode, size_mod=4)
    model.load_state_dict(torch.load(args.model_path)[args.params_flag], strict=True)
    model.eval()
    model = model.to(device)
    
    st_time = time.time()

    os.makedirs(args.output, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.input, '*')))
    for idx, path in enumerate(paths):
        vname, _ = get_filename_ext(path)
        logging.info(f'Testing {idx + 1}/{len(paths)} {path}...')
        
        if os.path.exists(os.path.join(args.output, f'{vname}.mp4')):
            logging.info(f'Skip {idx + 1}/{len(paths)} {path}, because it has been processed.')
            continue
        
        # inference
        try:
            with torch.no_grad():
                model_forward_video_mp42yuv2mp4_y(
                    model=model, src_mp4_path=path, dst_mp4_dir=args.output, dst_name=f'{vname}.mp4',
                    pre_scale=args.pre_scale, scale=args.scale, size_mod=args.size_mod,
                    interpolate_mode=args.interpolate_mode, min_max=(0, 1),
                    crf=args.crf, yuv2mp4_flag=args.yuv2mp4_flag, remove_yuv=True, device=device
                )
        except Exception as error:
            logging.warning(f'Error {error} {path}!')
    
    ed_time = time.time()
    logging.info(f'Total time {(ed_time - st_time) / 60} minutes.')


'''
conda activate basicsr
cd /mnt/nfs1/hrbai/workspace/CloudSR_Inference

CUDA_VISIBLE_DEVICES=0 \
python inference_cloudsr.py \
    --model_path /mnt/nfs1/hrbai/workspace/CloudSR_Inference/ckpt/cloudsr_v4_model.pth \
    --input /path/to/input/mp4/videos \
    --output /path/to/save/output/videos \
    --crf 27.8 \
    --scale 1.5
    # --scale 2
'''
if __name__ == '__main__':
    main()
