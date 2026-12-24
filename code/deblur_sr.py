import cv2
import glob
import random
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

class RDBConv(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(RDBConv, self).__init__()
        self.conv = nn.Conv2d(in_channels=input_dim, out_channels=output_dim, kernel_size=3, padding=1, stride=1)
        self.relu = nn.ReLU()
    
    def forward(self,x):
        out = self.conv(x)
        out = self.relu(out)
        return torch.cat((x, out),1)


class RDB(nn.Module):
    def __init__(self, nb_layers, input_dim, growth_rate):
        super(RDB,self).__init__()
        self.layer = self._make_layer(nb_layers, input_dim, growth_rate)
        self.conv1x1 = nn.Conv2d(in_channels=input_dim + nb_layers * growth_rate, out_channels=input_dim, kernel_size=1, stride=1, padding=0)
        
    def _make_layer(self, nb_layers, input_dim, growth_rate):
        layers = []
        for i in range(nb_layers):
            layers.append(RDBConv(input_dim + i * growth_rate, growth_rate))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.layer(x)
        out = self.conv1x1(out) 
        return out + x


# ------------------------------------------ UNet Backbone ------------------------------------------


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True))

    def forward(self, x):
        return self.double_conv(x)


class TripleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.triple_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True))

    def forward(self, x):
        return self.triple_conv(x)


class DownConv(nn.Module):
    def __init__(self, in_channels, out_channels, num_conv=2):
        super().__init__()
        if num_conv == 2:
            self.pool_conv = nn.Sequential(
                nn.AvgPool2d(2),
                DoubleConv(in_channels, out_channels))
        else:
            self.pool_conv = nn.Sequential(
                nn.AvgPool2d(2),
                TripleConv(in_channels, out_channels))

    def forward(self, x):
        return self.pool_conv(x)


class ResBlock(nn.Module):
    def __init__(self, dim):
        super(ResBlock, self).__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1))
         
    def forward(self, x):
        out = x + self.conv_block(x)
        return out


class UpCatConvResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=False):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.resblock1 = ResBlock(out_channels)
        self.subpixel = nn.PixelShuffle(2)

    def interpolate(self, x):
        x = torch.cat([x, x, x, x], dim=1)
        x = self.subpixel(x)
        return x

    def forward(self, x1, x2):
        x1 = self.interpolate(x1)
        diffY, diffX = x2.size()[2] - x1.size()[2], x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        out = self.conv(x)
        out1 = self.resblock1(out)
        return out1


# ------------------------------------------ CloudSR Network ------------------------------------------


class CloudSR(nn.Module):

    def __init__(self, channel=1, rdn_growth_rate=48, rdn_rdb_number=3, unet_ngf=8, scale=1.0, interpolate_mode='bilinear', size_mod=4):
        super(CloudSR, self).__init__()
        
        self.rdn_SFF1 = nn.Conv2d(in_channels=channel, out_channels=rdn_growth_rate, kernel_size=3, padding=1, stride=2)
        self.rdn_SFF2 = nn.Conv2d(in_channels=rdn_growth_rate, out_channels=rdn_growth_rate, kernel_size=3, padding=1, stride=2)
        self.rdn_RDB1 = RDB(nb_layers=rdn_rdb_number, input_dim=rdn_growth_rate, growth_rate=rdn_growth_rate)
        self.rdn_RDB2 = RDB(nb_layers=rdn_rdb_number, input_dim=rdn_growth_rate, growth_rate=rdn_growth_rate)
        self.rdn_RDB3 = RDB(nb_layers=rdn_rdb_number, input_dim=rdn_growth_rate, growth_rate=rdn_growth_rate)
        self.rdn_GFF1 = nn.Conv2d(in_channels=rdn_growth_rate * 3, out_channels=rdn_growth_rate, kernel_size=1, padding=0)
        self.rdn_GFF2 = nn.Conv2d(in_channels=rdn_growth_rate, out_channels=rdn_growth_rate, kernel_size=3, padding=1)
        self.rdn_upconv = nn.ConvTranspose2d(in_channels=rdn_growth_rate, out_channels=rdn_growth_rate, kernel_size=2, stride=2, padding=0)
        self.rdn_upconv2 = nn.ConvTranspose2d(in_channels=rdn_growth_rate, out_channels=channel, kernel_size=2, stride=2, padding=0)
        
        self.unet_inconv1 = DoubleConv(channel, 3 * unet_ngf)
        self.unet_down0 = DownConv(3 * unet_ngf, 5 * unet_ngf)
        self.unet_d0_resnet = nn.Sequential(ResBlock(5 * unet_ngf),)
        self.unet_down1 = DownConv(5 * unet_ngf, 9 * unet_ngf)
        self.unet_d1_resnet = nn.Sequential(ResBlock(9 * unet_ngf),)
        self.unet_down2 = DownConv(9 * unet_ngf, 16 * unet_ngf)
        self.unet_d2_resnet = nn.Sequential(ResBlock(16 * unet_ngf),)
        self.unet_down3 = DownConv(16 * unet_ngf, 28 * unet_ngf, num_conv=3)
        self.unet_d3_resnet = nn.Sequential(ResBlock(28 * unet_ngf),)
        self.unet_up3_resnet = UpCatConvResBlock(44 * unet_ngf, 16 * unet_ngf)
        self.unet_up2_resnet = UpCatConvResBlock(25 * unet_ngf, 9 * unet_ngf)
        self.unet_up1_resnet = UpCatConvResBlock(14 * unet_ngf, 5 * unet_ngf)
        self.unet_up0_resnet = UpCatConvResBlock(8 * unet_ngf, 3 * unet_ngf)
        self.unet_outconv1 = nn.Conv2d(3 * unet_ngf, channel, 3, 1, 1, bias=False)
        
        self.scale = scale
        self.interpolate_mode = interpolate_mode
        self.size_mod = size_mod

    def rdn_forward(self, x):
        b, c, h, w = x.size()
 ## 
        # # 计算需要的padding
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4

        # 对输入进行padding
        x_padded = F.pad(x, (0, pad_w, 0, pad_h),mode='constant', value=0)
        
        f_ = self.rdn_SFF1(x_padded)
        f_0 = self.rdn_SFF2(f_)
        f_1 = self.rdn_RDB1(f_0)
        f_2 = self.rdn_RDB2(f_1)
        f_3 = self.rdn_RDB3(f_2)
        f_D = torch.cat((f_1, f_2, f_3), 1)
        f_1x1 = self.rdn_GFF1(f_D)
        f_GF = self.rdn_GFF2(f_1x1)
        f_DF = f_GF + f_0
        f_upconv = self.rdn_upconv(f_DF)
        f_conv2 = self.rdn_upconv2(f_upconv)
        f_conv2 = f_conv2[:, :, :h, :w]
        x_padded = x_padded[:, :, :h, :w]
        
        return f_conv2 + x_padded
    
    def unet_forward(self, x):
        x0 = self.unet_inconv1(x)
        # downsample
        x1 = self.unet_down0(x0)  # 1/2
        x1 = self.unet_d0_resnet(x1)
        x2 = self.unet_down1(x1)  # 1/4
        x2 = self.unet_d1_resnet(x2)
        x3 = self.unet_down2(x2)  # 1/8
        x3 = self.unet_d2_resnet(x3)
        x4 = self.unet_down3(x3)  # 1/16
        x4 = self.unet_d3_resnet(x4)
        # upsample
        x5 = self.unet_up3_resnet(x4, x3)  # 1/8
        x5 = self.unet_up2_resnet(x5, x2)  # 1/4
        x5 = self.unet_up1_resnet(x5, x1)  # 1/2
        x5 = self.unet_up0_resnet(x5, x0)  # 1
        x5 = self.unet_outconv1(x5)
        out = x + x5
        return out

    def forward(self, x, alpha=0.25):
        
        b, c, h, w = x.size()
        
        x_up = F.interpolate(x, scale_factor=self.scale, mode=self.interpolate_mode)
        
        h_out, w_out = int(h * self.scale), int(w * self.scale)  # output 1080p
        x = self.rdn_forward(x)
        if h != h_out or w != w_out:
            x = F.interpolate(x, scale_factor=self.scale, mode=self.interpolate_mode)
        out = self.unet_forward(x)
        
        out = (1-alpha) * x_up + alpha * out
        
        return out
    
    



def main():
    sr_scale  = 2
    weight_path = '/mnt/nfs0/hrbai/workspace/CloudSR_Inference/ckpt/cloudsr_v4_model.pth'
    model = CloudSR(channel=1, rdn_growth_rate=48, rdn_rdb_number=3, unet_ngf=8, scale=sr_scale, interpolate_mode='bilinear', size_mod=4) 
    loadnet = torch.load(weight_path)
    if "params_ema" in loadnet:
        keyname = "params_ema"
    else:
        keyname = "params"
    weight=loadnet[keyname]
    
    model.load_state_dict(weight, strict=True)
    model.eval()
    model.cuda()
    
    output_folder = 'output_images_repair1'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)
        
    alpha = np.ones((1,1), dtype='float32') * 1   # 这里1.0为强度控制参数，范围在0-1之间 ，0为最弱，1为最强
    
    lst = glob.glob('/mnt/nfs0/tianlang/tianlang/duanshipin_copy/tmp/*.jpg')
    lst.sort()
    random.seed(0)
    random.shuffle(lst)
    # sample_num = min(len(lst), 1000)
    # print(sample_num)

    scale = sr_scale
    for img_name in lst:
        
        img = cv2.imread(img_name)
        img_name=img_name.split('/')[-1].split('.')[0]    # 获取保存的文件名
        h,w,c = img.shape
        img_ = cv2.resize(img,(int(w*scale),int(h*scale)),interpolation=cv2.INTER_LINEAR)
        img_ = cv2.cvtColor(img_, cv2.COLOR_BGR2YUV)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        inp_y = img[:,:,:1]
        inp_y = inp_y.reshape(1, 1, inp_y.shape[0], inp_y.shape[1])
        inp_y = np.float32(inp_y / 255.0)
        
        inp_y = torch.from_numpy(inp_y).cuda()
        alpha_ = torch.from_numpy(alpha).cuda()
        
        out1 = model(inp_y,alpha_)
        out1 = out1.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        
        img_[:,:,0] = (out1 * 255.0).round().astype(np.uint8)
        output_img = cv2.cvtColor(img_, cv2.COLOR_YUV2RGB)
        output_path = f'{output_folder}/{img_name}.png'
        cv2.imwrite(output_path, cv2.cvtColor(output_img,cv2.COLOR_RGB2BGR))
        


if __name__ == '__main__':
    main()


