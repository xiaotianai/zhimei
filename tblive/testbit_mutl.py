import os
import subprocess
os.environ['LD_LIBRARY_PATH'] = '/opt/transfix/s265live/lib64:/opt/transfix/s266enc-0.0.3/lib64:' + os.environ.get('LD_LIBRARY_PATH', '')
def get_video_bitrate(video_path):
    command = f'/opt/transfix/ffmpeglive-5.1.2.20240711/bin/ffprobe -v error -select_streams v:0 -show_entries stream=bit_rate -of default=noprint_wrappers=1:nokey=1 "{video_path}"'
    try:
        output = subprocess.check_output(command, shell=True, stderr=subprocess.STDOUT)
        bitrate = int(output.decode('utf-8').strip())
        return bitrate
    except subprocess.CalledProcessError as e:
        print(f"Error processing {video_path}: {e.output.decode('utf-8')}")
        return None

def process_videos_in_folder(folder_path):
    total_bitrate = 0
    video_count = 0
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith(('.mp4', '.avi', '.mkv', '.mov')):  # 根据需要添加其他视频格式
                video_path = os.path.join(root, file)
                bitrate = get_video_bitrate(video_path)
                if bitrate is not None:
                    total_bitrate += bitrate
                    video_count += 1
                    print(f"{video_path} 的比特率为: {bitrate / 1000:.2f} kbps")
    
    if video_count > 0:
        average_bitrate = total_bitrate / video_count
        print(f"所有视频的平均比特率为: {average_bitrate / 1000:.2f} kbps")
    else:
        print("没有找到任何视频文件。")

if __name__ == "__main__":
    folder_to_test = "/mnt/nfs0/jialin/BasicIR/datasets/zhubao/detail5"
    process_videos_in_folder(folder_to_test)
