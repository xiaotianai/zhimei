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
import numpy as np
logging.basicConfig(format="%(asctime)s - %(levelname)s: %(message)s", datefmt="%m/%d/%Y %H:%M:%S", level=logging.INFO)
from rdn_483 import RDN as RDN   ## 智美1.3 detail
# from lier_arch import RDN as RDN   ## 烈儿宝贝
# from basicvsrpp_arch import BasicVSRPlusPlus
# from toy import UNetVEAlqv13_w2d_np
# weight_path = 'tblive1.0_500.pth'
# weight_path = 'model_epoch_2000.pth'    ## 烈儿宝贝
# weight_path = '/mnt/nfs0/jialin/BasicIR/experiments/deblock_kd/models/net_g_latest.pth'     ## 智美1.4
weight_path = '/mnt/nfs2/tianlang/tblive/train_RDN483-bm2_Distillation_INPUT_pro_noVC_mae1k_edge1w_perc0_onlyText_0315_100000.pth'   #  智美1.3
# from cloudsr_arch import CloudSR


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
    parser.add_argument('--model_path', type=str, default='train_RDN483-bm2_Distillation_INPUT_pro_noVC_mae1k_edge1w_perc0_onlyText_0315_100000.pth')
    parser.add_argument('--params_flag', type=str, default='params_ema')
    parser.add_argument('--input', type=str, default='/mnt/nfs2/tianlang/duanshipin_copy/fuzhuang', help='input test video folder')
    parser.add_argument('--output', type=str, default='/mnt/nfs2/tianlang/duanshipin_copy/fuzhuang_detail', help='output folder')
    parser.add_argument('--pre_scale', type=float, default=1.0, help='pre-scale')
    parser.add_argument('--scale', type=float, default=2.0)
    parser.add_argument('--size_mod', type=float, default=1.0)
    parser.add_argument('--crf', type=float, default=20, help='if 0, lossless')
    parser.add_argument('--interpolate_mode', type=str, default='bilinear', help='interpolate mode for resize')
    parser.add_argument('--yuv2mp4_flag', type=str, default='cloudsr', help='the yuv_to_mp4 function, optional: cloudsr/cloudsr_hanzhang')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # setup model
    model = RDN(channel=1, growth_rate=48, rdb_number=3)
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
