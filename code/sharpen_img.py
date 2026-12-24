import matplotlib.pyplot as plt
from skimage import io
import numpy as np

file_name='/home/tianlang.12/tianlang/智美code_模型/daogou_frames/frame_0000.png';
img = io.imread(file_name)

img = img * 1.0

thre = img.mean()

# -100 - 100
contrast = 30.0

img_out = img * 1.0

if contrast <= -255.0:
    img_out = (img_out >= 0) + thre -1
elif contrast > -255.0 and contrast < 0:
    img_out = img + (img - thre) * contrast / 255.0   
elif contrast < 255.0 and contrast > 0:    
    new_con = 255.0 *255.0 / (256.0-contrast) - 255.0
    img_out = img + (img - thre) * new_con / 255.0
else:
    mask_1 = img > thre 
    img_out = mask_1 * 255.0

img_out = img_out / 255.0 

# 饱和处理
mask_1 = img_out  < 0 
mask_2 = img_out  > 1

img_out = img_out * (1-mask_1)
img_out = img_out * (1-mask_2) + mask_2

img_out = (img_out * 255).clip(0, 255).astype(np.uint8)
io.imsave('enhance——30.png', img_out)
