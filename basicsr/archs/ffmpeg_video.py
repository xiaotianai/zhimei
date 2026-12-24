import argparse
import cv2
import glob
import math
import numpy as np
import os
import torch
from numba import jit
from path import Path
from torch.nn import functional as F
from collections import OrderedDict 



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
    fps  = video.get(cv2.CAP_PROP_FPS)

    cmd = '/usr/local/bin/ffmpeg -i {} -vsync 0 -pix_fmt yuv420p  -y {}'.format(video_path, in_yuv)
    os.system(cmd)
    
    
    params = "-c:v libx264 -pix_fmt yuv420p -preset medium"
    out_mp4 = os.path.join(args.outdir,video_name)
    command = '/usr/local/bin/ffmpeg -s {}x{} -r {} -vsync 0 -i {} {} -crf 17 {} -y'.format(width, height, fps, in_yuv, params, out_mp4)
    os.system(command)

    os.system("rm -f {}".format(in_yuv))


    




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, default='/mnt/nfs1/ziqian/temporal_data/deblur_src_deblur_enhance_qp_0', help='Input image or folder')
    args = parser.parse_args()
    args.outdir='/mnt/nfs1/ziqian/temporal_data/deblur_src_deblur_enhance_qp_0_crf_17'
    os.makedirs(args.outdir, exist_ok=True)

    # for video_folder in os.listdir(args.input_dir):
    #     video_path=os.path.join(args.input_dir,video_folder)
    #     for video_name in os.listdir(video_path):
    #         args.input_dir_single = os.path.join(video_path,video_name)
    #         if  args.input_dir_single [-4:]=='.mp4':
    #             main(args)

    for video_name in os.listdir(args.input_dir):   
        args.input_dir_single = os.path.join(args.input_dir,video_name)
        if  args.input_dir_single [-4:]=='.mp4':
            main(args)

