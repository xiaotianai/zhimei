import os
import subprocess
import csv
import re

def get_psnr_ssim(video1, video2):
    # PSNR
    psnr_cmd = [
        '/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg', '-i', video1, '-i', video2,
        '-lavfi', 'psnr',
        '-f', 'null', '-'
    ]
    psnr_proc = subprocess.run(psnr_cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, check=True)
    psnr_output = psnr_proc.stderr.decode()
    psnr_match = re.search(r'average:\s*([0-9.]+)', psnr_output)
    psnr_value = float(psnr_match.group(1)) if psnr_match else None

    # SSIM
    ssim_cmd = [
        '/home/tianlang.12/tianlang/ffmpeg-7.0.2-amd64-static/ffmpeg', '-i', video1, '-i', video2,
        '-lavfi', 'ssim',
        '-f', 'null', '-'
    ]
    ssim_proc = subprocess.run(ssim_cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, check=True)
    ssim_output = ssim_proc.stderr.decode()
    ssim_match = re.search(r'All:\s*([0-9.]+)', ssim_output)
    ssim_value = float(ssim_match.group(1)) if ssim_match else None

    return psnr_value, ssim_value

def batch_compare_psnr_ssim(folder_a, folder_b, output_csv):
    results = []
    files_a = [f for f in os.listdir(folder_a) if f.lower().endswith(('.mp4', '.avi', '.mkv', '.mov', '.flv', '.wmv'))]
    for file_a in files_a:
        file_b = file_a
        path_a = os.path.join(folder_a, file_a)
        path_b = os.path.join(folder_b, file_b)
        if not os.path.exists(path_b):
            print(f'{file_b} 在 {folder_b} 不存在，跳过')
            continue
        print(f'对比 {file_a} 和 {file_b}...')
        psnr, ssim = get_psnr_ssim(path_a, path_b)
        results.append({
            'file_a': file_a,
            'file_b': file_b,
            'psnr': psnr,
            'ssim': ssim
        })
    with open(output_csv, 'w', newline='', encoding='utf-8') as wf:
        fieldnames = ['file_a', 'file_b', 'psnr', 'ssim']
        writer = csv.DictWriter(wf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

if __name__ == '__main__':
    folder_a = '/home/tianlang.12/tianlang/c500_seg4_shift12_1080p_val5/generated_videos'  # 原视频文件夹
    folder_b = '/home/tianlang.12/tianlang/智美code_模型/generated_videos_sr_2'  # 处理后视频文件夹
    output_csv = 'psnr_ssim_results_2.csv'  # 输出 CSV 文件名
    batch_compare_psnr_ssim(folder_a, folder_b, output_csv)