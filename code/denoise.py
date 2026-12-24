import matplotlib.pyplot as plt
from skimage import io, img_as_ubyte
from skimage.restoration import denoise_tv_chambolle
import numpy as np
file_name='/home/tianlang.12/tianlang/智美code_模型/daogou_frames/frame_0000.png';
img=io.imread(file_name)

denoise_img = denoise_tv_chambolle(img, weight=0.1)





img_out = (denoise_img * 255).clip(0, 255).astype(np.uint8)
io.imsave('denoise.png', img_as_ubyte(img_out))