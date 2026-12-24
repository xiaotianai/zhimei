#!/usr/bin/python
#****************************************************************#
# ScriptName: get_video_avg_bitrate.py
# Author: meiguang.jmg@alibaba-inc.com
# Create Date: 2022-04-07 11:27
# Modify Author: meiguang.jmg@alibaba-inc.com
# Modify Date: 2022-04-07 11:27
# Function: 
#***************************************************************#

import os
from path import Path
import ffmpeg
import argparse
import subprocess
import json

def parse_stream(url):#只要分辨率和帧率一致即可
    streams_infos= {}
    cmd = 'ffprobe -print_format json -show_format -show_streams ' + url

    # print(cmd)
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,shell=True)
    datas = bytes.decode(result.stdout)
    load_dict = json.loads(datas)

    streams = load_dict['streams']
    for i in range(len(streams)):
        if streams[i]['codec_type'] == 'video':
            streams_infos['width'] = streams[i]['width']
            streams_infos['height'] = streams[i]['height']
            streams_infos['bitrate'] = streams[i]['bit_rate']
            return streams[i]['bit_rate']

    
if __name__ == '__main__':
    # ------------------------- usage --------------------------------------- #
    # python get_video_avg_bitrate.py --input_folder TBS_result/ 
    # python get_video_avg_bitrate.py --input_video xxx.mp4
    parser = argparse.ArgumentParser(description='Eval')
    parser.add_argument("--input_folder", type=str, default='', help="input videos")
    parser.add_argument("--input_video",  type=str, default='', help="input video path")
    args = parser.parse_args()

    ave_bitrate = 0
    if args.input_video == '':
        ifile = open(os.path.join(args.input_folder, 'bitrate.txt'), 'w')    
        eval_type = '*.mp4'
        input_videos = sorted(Path(args.input_folder).files(eval_type))
        for input_video in input_videos:
            try:
                bitrate = float(parse_stream(input_video)) / 1000
                print([input_video.split('/')[-1], bitrate])
                ifile.write(input_video.split('/')[-1] + ': ' + str(bitrate) + '\n')
                ave_bitrate += bitrate
            except:
                continue
        print('avg bitrate: {}'.format(ave_bitrate/len(input_videos)))
        ifile.write('avg bitrate: {}.\n'.format(ave_bitrate/len(input_videos)))
        ifile.close()
    else:
        bitrate = float(parse_stream(args.input_video)) / 1000
        print([args.input_video.split('/')[-1], bitrate])
        


