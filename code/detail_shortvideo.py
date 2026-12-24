import cv2
import glob
import random
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
# import imageio
import numpy as np
import time
from rdn_483 import RDN
import itertools
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def mask_adjust(item_idle_frame):
    # item_idle_frame = cv2.cvtColor(item_idle_frame, cv2.COLOR_BGR2RGB)
    # mask处理
    r_channel, g_channel, b_channel, alpha_channel = cv2.split(item_idle_frame)
    idle_image_frame = cv2.merge((r_channel, g_channel, b_channel))
    idle_alpha_frame = cv2.merge((alpha_channel, alpha_channel, alpha_channel))
    base_result_frame = cv2.hconcat([idle_image_frame, idle_alpha_frame])
    merge_height_size = base_result_frame.shape[0]
    merge_width_size = base_result_frame.shape[1]

    # 调整1080
    change_new_image_width_size = 1080 * 2
    # 横向缩小比例
    change_ratio = change_new_image_width_size / merge_width_size
    # 纵向缩减比例
    change_new_image_height_size = int(merge_height_size * change_ratio)

    # 大小不达标需要调整， h264高度需要被2整除。
    if (change_new_image_height_size % 2) != 0:
        change_new_image_height_size = change_new_image_height_size + 1
        pass

    # 修改图像大小
    base_result_frame = cv2.resize(
        base_result_frame, (change_new_image_width_size, change_new_image_height_size)
    )
    return base_result_frame, change_new_image_height_size, change_new_image_width_size


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(mid_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class TripleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 3"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.triple_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(mid_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )

    def forward(self, x):
        return self.triple_conv(x)

class DownConv(nn.Module):
    """Downscaling with avgpool then double/triple conv"""

    def __init__(self, in_channels, out_channels, num_conv=2):
        super().__init__()
        if num_conv == 2:
            self.pool_conv = nn.Sequential(
                nn.AvgPool2d(2),
                DoubleConv(in_channels, out_channels)
            )
        else:
            self.pool_conv = nn.Sequential(
                nn.AvgPool2d(2),
                TripleConv(in_channels, out_channels)
            )

    def forward(self, x):
        return self.pool_conv(x)

class ResnetBlock(nn.Module):
    """Define a mobile-version Resnet block"""

    def __init__(self, dim):
        super(ResnetBlock, self).__init__()

        self.conv_block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
        )
         
    def forward(self, x):
        """Forward function (with skip connections)"""
        out = x + self.conv_block(x)  # add skip connections
        return out


class UpCatConvResNet_np(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels, bilinear=False):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.Upsample(scale_factor=2, mode='nearest', align_corners=None)
            # self.up = nn.ConvTranspose2d(in_channels , in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)
        
        self.resblock1 = ResnetBlock(out_channels)
        self.subpixel = nn.PixelShuffle(2)

    def interpolate(self, x):
        tensor_temp = x
        for i in range(3):
            tensor_temp = torch.cat((tensor_temp, x), 1)
        x = tensor_temp
        x = self.subpixel(x)
        return x

    def forward(self, x1, x2):
        x1 = self.interpolate(x1)

        x = torch.cat([x2, x1], dim=1)
        out = self.conv(x)

        ##Resnet
        out1 = self.resblock1(out)
       
        return out1

class UNetVEAlqv13_w2d_np(nn.Module):
    """Defines a U-Net video enhancement network

    Arg:
        num_in_ch (int): Channel number of inputs. Default: 3.
        num_feat (int): Channel number of base intermediate features. Default: 64.
        skip_connection (bool): Whether to use skip connections between U-Net. Default: True.
    """

    def __init__(self, num_in_ch=3, ngf=16):
        super(UNetVEAlqv13_w2d_np, self).__init__()
        self.padder_size = 16
        self.inconv1 = DoubleConv(num_in_ch, 3*ngf)
        # downsample
        self.down0 = DownConv(3*ngf, 5*ngf)

        self.d0_resnet = nn.Sequential(
            ResnetBlock(5*ngf),
        )
        self.down1 = DownConv(5*ngf, 9*ngf)


        self.d1_resnet = nn.Sequential(
            ResnetBlock(9*ngf),
        )

        self.down2 = DownConv(9*ngf, 16*ngf)

        self.d2_resnet = nn.Sequential(
            ResnetBlock(16*ngf),
        )
        self.down3 = DownConv(16*ngf, 28*ngf, num_conv=3)

        self.d3_resnet = nn.Sequential(
            ResnetBlock(28*ngf),
        )

        #resnet_up
        self.up3_resnet = UpCatConvResNet_np(44*ngf, 16*ngf)
        self.up2_resnet = UpCatConvResNet_np(25*ngf, 9*ngf)
        self.up1_resnet = UpCatConvResNet_np(14*ngf, 5*ngf)
        self.up0_resnet = UpCatConvResNet_np(8*ngf, 3*ngf)

        # extra convolutions
        self.outconv1 = nn.Conv2d(3*ngf, num_in_ch, 3, 1, 1, bias=False)
        
        self.scale = 1 
        self.interpolate_mode = 'bilinear'


    def forward(self, x,alpha):
        
        
        # x = F.interpolate(x, scale_factor=self.scale, mode=self.interpolate_mode)
        
        x, H, W = self.check_image_size(x)

        x0 = self.inconv1(x)
        # downsample
        x1 = self.down0(x0)  # 1/2
        x1 = self.d0_resnet(x1)
        x2 = self.down1(x1)  # 1/4
        x2 = self.d1_resnet(x2)
        x3 = self.down2(x2)  # 1/8
        x3 = self.d2_resnet(x3)
        x4 = self.down3(x3)  # 1/16
        x4 = self.d3_resnet(x4)

        x5 = self.up3_resnet(x4, x3)  # 1/8
        x5 = self.up2_resnet(x5, x2)  # 1/4
        x5 = self.up1_resnet(x5, x1)  # 1/2
        x5 = self.up0_resnet(x5, x0)  # 1
        x5 = self.outconv1(x5)
        out = x + x5
        out = (1-alpha) * x + alpha * out
        
        return out[..., :H, :W]

        # return out
    
    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode='reflect')
        return x, h, w




def main():
    
    sr_scale  = 1
    # weight_path = 'zhimei_pro_video_enhance_model.pth'
    weight_path = '/home/tianlang.12/tianlang/智美code_模型/tblive/train_RDN483-bm2_Distillation_INPUT_pro_noVC_mae1k_edge1w_perc0_onlyText_0315_100000.pth'
    output_folder = '/home/tianlang.12/tianlang/智美code_模型/桑兰repair_result'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)
    # model = UNetVEAlqv13_w2d_np(num_in_ch=1,ngf=8)  # pro
    # model = UNetVEAlqv13_w2d_np(num_in_ch=1,ngf=4)  # repair
    model = RDN(channel=1, growth_rate=48, rdb_number=3)  # detail
    loadnet = torch.load(weight_path)
    if "params_ema" in loadnet:
        keyname = "params_ema"
    else:
        keyname = "params"
    weight=loadnet[keyname]
    
    model.load_state_dict(weight, strict=True)
    model.eval()
    model.cuda()
    alpha = np.ones((1,1), dtype='float32')* 1  # 这里1.0为强度控制参数，范围在0-1之间 ，0为最弱，1为最强
    # 分别对jpg和png文件进行glob，然后合并结果
    # jpg_files = glob.glob('服装图片/*.jpg')
    png_files = glob.glob('/home/tianlang.12/tianlang/智美code_模型/桑兰frames/*.png')

# 使用itertools.chain将两个列表合并
    lst = list(itertools.chain([], png_files))
    lst.sort()
    random.seed(0)
    random.shuffle(lst)

    print(len(lst))

    for img_name in lst:
        
        
        img = cv2.imread(img_name, cv2.IMREAD_UNCHANGED)
        start_time = time.time()
        img = (img / 65535.0 * 255).astype(np.uint8)
        # print(img_name)
        if img is None:
            print(f"Could not read image: {img_name}. Skipping this file.")
            # 使用 continue 表示继续下一个循环迭代（假设在循环中运行）
            continue
        img_name = img_name.split('/')[-1].split('.')[0]    # 获取保存的文件名
        h, w = img.shape[:2]
        c = img.shape[2] if len(img.shape) == 3 else 1
        if c == 4:
            bgr = img[:, :, :3]
            alpha_channel = img[:, :, 3]
        elif c == 3:
            bgr = img
            alpha_channel = None
        else:
            print(f"Unsupported channel count: {c}. Skipping this file.")
            continue

        
        # img = cv2.resize(img,(int(w * sr_scale),int(h * sr_scale)),interpolation=cv2.INTER_LINEAR)
        img_ = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        
        inp_y = img_[:,:,:1]
        inp_y = inp_y.reshape(1, 1, inp_y.shape[0], inp_y.shape[1])
        inp_y = np.float32(inp_y / 255.0)
        
        inp_y = torch.from_numpy(inp_y).cuda()
        alpha_ = torch.from_numpy(alpha).cuda()
        
        out1 =  model(inp_y,alpha_)
        print('处理时间',time.time()-start_time)

        out1 = out1.data.squeeze().float().cpu().clamp_(0, 1).numpy()

        img_[:,:,0] = (out1 * 255.0).round().astype(np.uint8)

        output_img = cv2.cvtColor(img_, cv2.COLOR_YUV2RGB)
        # 合成输出
        if alpha_channel is not None:
            if alpha_channel.shape != output_img.shape[:2]:
                alpha_channel = cv2.resize(alpha_channel, (output_img.shape[1], output_img.shape[0]), interpolation=cv2.INTER_NEAREST)
            output_img = np.dstack((output_img, alpha_channel))
        output_path = f'{output_folder}/{img_name}.png'

        # 拆分alpha通道，然后做拼接
        # output_img, _, _ = mask_adjust(output_img)


        cv2.imwrite(output_path, cv2.cvtColor(output_img, cv2.COLOR_RGBA2BGRA))
        # print('单帧耗时',time.time()-start_time)
        


if __name__ == '__main__':
    main()