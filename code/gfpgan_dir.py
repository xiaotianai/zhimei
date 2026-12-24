import os
import cv2
import base64
import requests
import json
from tqdm import tqdm
import numpy as np
import time

def base64_to_cv2_image(base64_str):
    # Decode base64 string to bytes
    img_data = base64.b64decode(base64_str)

    # Convert bytes to numpy array
    np_arr = np.frombuffer(img_data, np.uint8)

    # Decode numpy array to OpenCV image
    img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)

    return img


def cv2_image_to_base64(img):
    # Encode image to bytes
    _, buffer = cv2.imencode(".png", img)

    # Convert bytes to base64 string
    img_base64 = base64.b64encode(buffer).decode("utf-8")

    return img_base64


def image_super_resolution(image_file):
    
    ori_image_base64 = cv2_image_to_base64(cv2.imread(image_file, cv2.IMREAD_UNCHANGED))
    start_time = time.time()
    item = {"oriImage": ori_image_base64, "bgUpsampling": False}
    
    response = requests.post(
        "http://jddh-algo-service.jdx.com/face_super_resolution",
        data=json.dumps(item),
        headers={"Content-type": "application/json"},
    )
    print('处理时间',time.time()-start_time)

    img_base64 = response.json()["resultImg"]

    img = base64_to_cv2_image(img_base64)

    return img


if __name__ == "__main__":
    image_folder = "AI数字人动作_10sframes"
    output_folder = "AI数字人动作_10sframes_result"
    os.makedirs(os.path.join(output_folder,image_folder), exist_ok=True)
    image_list = [
        os.path.join(image_folder, f)
        for f in os.listdir(image_folder)
        if os.path.isfile(os.path.join(image_folder, f))
    ]

    # 遍历所有子文件夹
    for sub_folder in os.listdir(image_folder):
        sub_folder_path = os.path.join(image_folder, sub_folder)
        if os.path.isdir(sub_folder_path):
            # 创建对应的输出子文件夹
            output_sub_folder_path = os.path.join(output_folder, sub_folder)
            os.makedirs(output_sub_folder_path, exist_ok=True)

            # 获取所有png图片文件的路径
            image_list = [
                os.path.join(sub_folder_path, f)
                for f in os.listdir(sub_folder_path)
                if os.path.isfile(os.path.join(sub_folder_path, f)) and f.endswith('.png')
            ]

            # 处理每个图片文件
            for image_file in tqdm(image_list):
                print(image_file)
                img = image_super_resolution(image_file)

                # 构建输出文件路径
                output_path = os.path.join(output_sub_folder_path, os.path.basename(image_file))
                print(output_path)
                # 保存处理后的图片
                cv2.imwrite(output_path, img)