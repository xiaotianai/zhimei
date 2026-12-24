import os
import cv2
import numpy as np

def calculate_diff(frame1, frame2):
    # 计算两个图像的均值和标准差
    mean1, std1 = cv2.meanStdDev(frame1)
    mean2, std2 = cv2.meanStdDev(frame2)
    # 计算颜色差异
    color_diff = np.sqrt(np.sum((mean1 - mean2)**2))
    return color_diff

def compare_videos(folder1, folder2):
    # 获取文件夹中的所有视频文件
    files1 = os.listdir(folder1)
    files2 = os.listdir(folder2)

    # 确保两个文件夹中有相同名称的文件
    common_files = set(files1).intersection(set(files2))

    for file in common_files:
        # 读取视频
        cap1 = cv2.VideoCapture(os.path.join(folder1, file))
        cap2 = cv2.VideoCapture(os.path.join(folder2, file))

        # 获取视频的分辨率
        height1 = cap1.get(cv2.CAP_PROP_FRAME_HEIGHT)
        width1 = cap1.get(cv2.CAP_PROP_FRAME_WIDTH)
        height2 = cap2.get(cv2.CAP_PROP_FRAME_HEIGHT)
        width2 = cap2.get(cv2.CAP_PROP_FRAME_WIDTH)

        # 比较分辨率
        if height1 != height2 or width1 != width2:
            print(f"Resolution mismatch for {file}")
        else:
            print(f"Resolution match for {file}")

        # 获取视频的第一帧
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()

        # 调整第二个视频的大小以匹配第一个视频的大小
        # frame2 = cv2.resize(frame2, (int(width1), int(height1)))

        # 计算颜色差异
        color_diff = calculate_diff(frame1, frame2)
        print(f'颜色差异 for {file}:', color_diff)

        # 释放视频
        cap1.release()
        cap2.release()

# 示例用法
folder1 = '/path/to/folder1'
folder2 = '/path/to/folder2'

compare_videos(folder1, folder2)


