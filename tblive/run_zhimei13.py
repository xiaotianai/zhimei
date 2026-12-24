import os
import subprocess
os.environ['LD_LIBRARY_PATH'] = '/opt/transfix/s265live/lib64:/opt/transfix/s266enc-0.0.3/lib64:' + os.environ.get('LD_LIBRARY_PATH', '')
# 设置要处理的顶级目录路径
top_directory = '/home/admin/tianlang/lier'  # 替换为实际路径
# 设置输出目录路径
output_directory = '/home/admin/tianlang/lierout'  # 替换为实际输出路径
# 如果输出目录不存在，则创建它
os.makedirs(output_directory, exist_ok=True)
# 遍历顶级目录中的所有子文件夹
for root, dirs, files in os.walk(top_directory):
    for file in files:
        if file.endswith(('.mp4', '.mkv', '.avi')):  # 检查视频文件格式
            input_file_path = os.path.join(root, file)
            
            # 获取文件名的最后一位数字
            crf_value = 21
            if file[-5].isdigit():
                if file[-5] == '1':
                    crf_value = 21
                elif file[-5] == '2':
                    crf_value = 23
                elif file[-5] == '3':
                    crf_value = 24
                elif file[-5] == '4':
                    crf_value = 26
            
            if crf_value is not None:
                # 使用ffprobe获取视频的帧率
                ffprobe_command = [
                    '/opt/transfix/ffmpeglive-5.1.2.20240711/bin/ffprobe',
                    '-v', 'error',
                    '-select_streams', 'v:0',
                    '-show_entries', 'stream=r_frame_rate',
                    '-of', 'default=noprint_wrappers=1:nokey=1',
                    input_file_path
                ]
                
                try:
                    fps_output = subprocess.check_output(ffprobe_command, text=True)
                    numerator, denominator = fps_output.split('/')
                    fps = float(numerator) / float(denominator)
                    # fps = float(fps_output.strip())
                except subprocess.CalledProcessError as e:
                    print(f"Error getting FPS for {input_file_path}: {e}")
                    continue
                # 构建输出文件路径
                relative_path = os.path.relpath(root, top_directory)
                output_subdirectory = os.path.join(output_directory, relative_path)
                os.makedirs(output_subdirectory, exist_ok=True)
                # Create the output file path with the subfolder structure.
                output_file_path = os.path.join(output_subdirectory, f"processed_{file}")
                # 构建并执行FFmpeg命令
                command = [
                    '/opt/transfix/ffmpeglive-5.1.2.20240711/bin/ffmpeg',
                    '-fpsprobesize', '8',
                    '-v', 'quiet',
                    '-threads:v', '3',
                    '-flush_packets', '1',
                    '-skip_estimate_duration_from_pts', '1',
                    '-i', input_file_path,
                    '-filter_complex', (
                        "[0:0]format=pix_fmts=yuv420p[2_0];"
                        "[2_0]hwupload_cuda=[3_0];"
                        "[3_0]tmpsvp=_if_cuda=1:_dll_name=/opt/transfix/tblive-zhimei-1.3.0/lib64/libenhancement.so:model_path=/opt/transfix/tblive-zhimei-1.3.0/share/tblive-zhimei-1.3.0/:model_type=TBLIVE_LIER:model_alpha=0.5[4_0];"
                        "[4_0]hwdownload=[5_0];"
                        "[5_0]format=pix_fmts=yuv420p[6_0]"
                    ),
                    '-map', '[6_0]',
                    '-codec:v', 'libs265',
                    '-bufsize:v', '10200000',
                    f'-crf:v', f'{crf_value}',
                    '-enc_time_base:v', '1/90000',
                    '-maxrate:v', '4000000',
                    '-preset:v', 'slow',
                    '-qmax:v', '45',
                    '-qmin:v', '20',
                    '-s:v', '1080x1920',
                    '-s265-params:v', (
                        "autopreset=0:b-adapt=0:bframes=3:fps={fps}:frame-threads=4:"
                        "hrd=0:info=0:keyint=120:open-gop=0:pools=16:psnr=1:"
                        "rc-lookahead=5:scenecut=0:ssim=1:tune=ssim:user-sei-uuid=0"
                    ),
                    '-time_base:v', '1:90000',
                    '-tune:v', 'ssim',
                    '-codec:a', 'copy',
                    '-flush_packets', '1',
                    '-avoid_negative_ts', '0',
                    '-muxdelay', '0',
                    '-copyts',
                    '-tmpsperf',
                    '-disable_dts_fixer',
                    '-fflags', '+invalid_dts',
                    '-vsync', 'passthrough',
                    output_file_path
                ]

                try:
                    subprocess.run(command, check=True)
                    print(f"Processed {input_file_path} with CRF {crf_value}")
                except subprocess.CalledProcessError as e:
                    print(f"Error processing {input_file_path}: {e}")
