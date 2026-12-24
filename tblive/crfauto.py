import re
import os
import subprocess
import os.path as osp
import cv2

# os.environ['LD_LIBRARY_PATH'] = '/usr/local/cuda-12/compat:' + os.environ.get('LD_LIBRARY_PATH', '')
# 加载路径，比如s265 s266 x264，根据机器情况选择
os.environ['LD_LIBRARY_PATH'] = '/mnt/nfs1/jiahui/pkg/s265-2.0.1/lib64:' + os.environ.get('LD_LIBRARY_PATH', '')

# os.environ['LD_LIBRARY_PATH'] = '/opt/transfix/s266enc-0.3.0/lib64:' + os.environ.get('LD_LIBRARY_PATH', '')

# os.environ['LD_LIBRARY_PATH'] = '/opt/transfix/x264-20201106/lib64:' + os.environ.get('LD_LIBRARY_PATH', '')



origin_url = '/mnt/nfs1/ziqian/temporal_data/pro_src_gan'
output_url = '/mnt/nfs0/tianlang/tianlang/tblive/detail_alpha0'
fps_ref_folder="/mnt/nfs1/ziqian/temporal_data/pro_src"
ffmpeg_bin = '/mnt/nfs1/jiahui/pkg/ffmpeg-4.2.2.20220831/bin/ffmpeg'

def create_video_from_frames(input_folder, output_video, fps,crf):
    """使用 FFmpeg 将帧拼接成一个视频."""
    ffmpeg_concat_command = [
        '/mnt/nfs1/jiahui/pkg/ffmpeg-4.2.2.20220831/bin/ffmpeg',
        '-framerate', str(fps),
        '-start_number', str(1),
        '-vsync', '0',
        '-i', os.path.join(input_folder, 'frame%08d_BasicVSRPP.png'),
        '-c:v', 'libs265',
        '-pix_fmt', 'yuv420p',
        '-crf', str(crf),
        '-vsync', 'vfr', 
        output_video
    ]
    print(ffmpeg_concat_command)
    print(f"Creating video {output_video} from frames in {input_folder}...")
    subprocess.run(ffmpeg_concat_command)

def process_all_subfolders(master_folder, output_folder, fps,crf):
    """遍历主文件夹中的每一个子文件夹，并生成对应的输出视频."""


    
    for subfolder in os.listdir(master_folder):
        subfolder_path = os.path.join(master_folder, subfolder)
        # 检查是否是目录
        if os.path.isdir(subfolder_path):
            # 为每个子文件夹生成对应的视频文件名
            output_video = os.path.join(output_folder, f"{subfolder}.mp4")
            ref_video=os.path.join(fps_ref_folder,f"{subfolder}.mp4")
            video = cv2.VideoCapture(ref_video)  
            fps  = video.get(cv2.CAP_PROP_FPS)
            print(subfolder_path)
            create_video_from_frames(subfolder_path, output_video, fps,crf)

class FFmpegError(Exception):
    pass


def err_log(vid, error_info, filename='error.log'):
    with open(filename, 'a') as fp:
        fp.write(f'{vid}: {error_info}\n')


def get_info(video_name):
    proc = subprocess.run([ffmpeg_bin, '-i', video_name], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    output = proc.stdout.decode('utf-8') + '\n' + proc.stderr.decode('utf-8')

    for line in output.split('\n'):
        if 'Video:' in line:
            mobj = re.match( r'.*Stream #(0:[01]).*, (\d*?)x(\d*?)[ ,].*, ([\d\.]*) fps.*', line)
            stream = mobj.group(1)
            width  = int(mobj.group(2))
            height = int(mobj.group(3))
            fps    = mobj.group(4)
            break
    else:
        raise FFmpegError
    return stream, width, height, fps

def test_bit(file_dir):
    video_files = [f for f in os.listdir(file_dir) if f.endswith('.mp4')] # 假设视频文件是MP4格式

# 通过 FFmpeg 获取码率的正则表达式
    bitrate_regex = re.compile(r'bitrate: (\d+) kb/s')

    total_bitrate = 0
    video_count = 0

    for video_file in video_files:
        # 构建 FFmpeg 命令
        ffmpeg_cmd = f'/mnt/nfs1/jiahui/pkg/ffmpeg-4.2.2.20220831/bin/ffmpeg -i "{os.path.join(file_dir, video_file)}" -f null -'

        # 执行 FFmpeg 命令
        process = subprocess.Popen(
            ffmpeg_cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        # 获取输出和错误信息
        _, stderr = process.communicate()
        stderr = stderr.decode('utf-8')

        # 从输出中检索平均码率
        bitrate_match = bitrate_regex.search(stderr)
        if bitrate_match:
            bitrate = int(bitrate_match.group(1))  # 码率单位是kbits/s
            print(f"文件 {video_file} 的码率: {bitrate} kb/s")
            total_bitrate += bitrate
            video_count += 1
        else:
            print(f"无法读取文件 {video_file} 的码率信息。")

    # 计算平均码率
    if video_count > 0:
        average_bitrate = total_bitrate / video_count
        print(f"所有视频文件的平均码率: {average_bitrate} kb/s")
        return average_bitrate
    else:
        print("没有视频文件或无法计算平均码率。")
    

# 计算相对误差
def relative_error(a, b):
    return abs((a - b) / a)

def main():
    # 确保输出文件夹存在
    os.makedirs(output_url, exist_ok=True)   
    lst = os.listdir(origin_url)     #  /home/admin/tianlang/tblive_test

    ori_bitrate = 2000
    

    # os.makedirs(output_url, exist_ok=True)
    crf = 23  # 初始值
    process_all_subfolders(origin_url, output_url,fps=25,crf=crf)
    result_bitrate=test_bit(output_url)
    error= relative_error(ori_bitrate,result_bitrate)
    while True:
        if error <= 0.1:
            print(f"码率对齐时的码率分别为原始码率 {ori_bitrate} kbps 和对齐后的码率 {result_bitrate} kbps")
            print('码率对齐的crf值为',crf)
            break
        else:
            if result_bitrate > ori_bitrate:
                crf += 1  # increase CRF if output bitrate is greater
                process_all_subfolders(origin_url, output_url,fps=25,crf=crf)
                result_bitrate=test_bit(output_url)
                error= relative_error(ori_bitrate,result_bitrate)
            else:
                crf -= 1  # decrease CRF if output bitrate is less
                process_all_subfolders(origin_url, output_url,fps=25,crf=crf)
                result_bitrate=test_bit(output_url)
                error= relative_error(ori_bitrate,result_bitrate)

if __name__ == '__main__':
    main()



