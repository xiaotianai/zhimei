import os
import subprocess

input_dir = 'generated_videos'      # 输入视频文件夹
output_dir = 'output_videos'    # 输出视频文件夹
os.makedirs(output_dir, exist_ok=True)

# 支持的扩展名
video_exts = ('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv')

for filename in os.listdir(input_dir):
    if filename.lower().endswith(video_exts):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        # 通过FFmpeg缩小分辨率为原来的一半
        cmd = [
            '/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg', '-i', input_path,
            '-vf', 'scale=iw/1.5:ih/1.5',
            '-c:a', 'copy',  # 保持音频不变
            output_path
        ]
        print(f'正在处理: {filename}')
        try:
            subprocess.run(cmd, check=True, stderr=subprocess.PIPE, stdout=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            error_msg = e.stderr.decode('utf-8') if hasattr(e.stderr, 'decode') else str(e.stderr)
            if 'width not divisible by 2' in error_msg or 'height not divisible by 2' in error_msg:
                print(f'跳过 {filename}，因分辨率不能被2整除。')
            else:
                print(f'处理 {filename} 时发生其他错误：{error_msg}')
            # 删除空文件
            if os.path.exists(output_path):
                try:
                    os.remove(output_path)
                    print(f'已删除空文件: {output_path}')
                except Exception as rm_e:
                    print(f'删除文件失败: {output_path}, 错误: {rm_e}')
            continue
print('全部处理完成。')