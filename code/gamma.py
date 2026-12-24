import matplotlib.pyplot as plt
from skimage import io
import numpy as np
file_name='/home/tianlang.12/tianlang/智美code_模型/enhance——30.png';
img=io.imread(file_name)

# -255.0 - 255.0  alpha -1.0 - 1.0 
Increment = 15.0
alpha = Increment/255.0

def Illumi_adjust(alpha, img):
    if alpha > 0 :
        img_out = img * (1 - alpha) + alpha * 255.0
    else:
        img_out = img * (1 + alpha)

    return img_out/255.0

img_out = Illumi_adjust(alpha, img)



img_out = (img_out * 255).clip(0, 255).astype(np.uint8)
io.imsave('gamma.png', img_out)