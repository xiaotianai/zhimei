import cv2
import glob
import random
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import imageio
import itertools

os.environ["CUDA_VISIBLE_DEVICES"] = "1"


class RDN(nn.Module):
    def __init__(self,channel,growth_rate,rdb_number):
        super(RDN,self).__init__()
        self.SFF1 = nn.Conv2d(in_channels = channel,out_channels = growth_rate,kernel_size = 3,padding = 1 , stride = 2)
        self.SFF2 = nn.Conv2d(in_channels = growth_rate,out_channels = growth_rate,kernel_size = 3,padding = 1 , stride = 2)
        self.RDB1 = RDB(nb_layers = rdb_number,input_dim=growth_rate,growth_rate=growth_rate)
        self.RDB2 = RDB(nb_layers = rdb_number,input_dim=growth_rate,growth_rate=growth_rate)
        self.RDB3 = RDB(nb_layers = rdb_number,input_dim=growth_rate,growth_rate=growth_rate)
        self.GFF1 = nn.Conv2d(in_channels = growth_rate*3,out_channels = growth_rate,kernel_size = 1,padding = 0 )
        self.GFF2 = nn.Conv2d(in_channels = growth_rate,out_channels = growth_rate,kernel_size = 3,padding = 1 )
        #self.upconv = nn.Conv2d(in_channels = 16, out_channels=4,kernel_size = 3,padding = 1)
        #self.pixelshuffle = nn.PixelShuffle(2)
        self.upconv = nn.ConvTranspose2d(in_channels=growth_rate,out_channels=growth_rate,kernel_size=2,stride=2, padding=0)#,output_padding=1)
        self.upconv2 = nn.ConvTranspose2d(in_channels = growth_rate,out_channels = channel,kernel_size =2,stride=2, padding=0)

        self.criterion = nn.L1Loss() 
        self.optimizer = torch.optim.Adam(self.parameters(),lr = 1e-3,betas=(0.9, 0.999))
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=[50, 75, 100], gamma=0.5)
        self.padder_size = 4
        
    def clip_out(self, x1, x2):
        if x1.size()[2] < x2.size()[2] or x1.size()[3] < x2.size()[3]:
            diffY = x2.size()[2] - x1.size()[2]
            diffX = x2.size()[3] - x1.size()[3]

            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                            diffY // 2, diffY - diffY // 2])
        else:
            x1 = x1[:,:,:x2.size()[2],:x2.size()[3]]
        return x1
        
    def forward(self,x,alpha):
        # x, H, W = self.check_image_size(x)
        
        f_ = self.SFF1(x)
        f_0 = self.SFF2(f_)
        f_1 = self.RDB1(f_0)
        f_2 = self.RDB2(f_1)
        f_3 = self.RDB3(f_2)
        f_D = torch.cat((f_1,f_2,f_3),1)
        f_1x1 = self.GFF1(f_D)
        f_GF = self.GFF2(f_1x1)
        f_DF = f_GF + f_0
        f_upconv = self.upconv(f_DF)
        f_conv2 = self.upconv2(f_upconv)
        f_conv2 = self.clip_out(f_conv2,x)
        out = f_conv2+x
        out = (1-alpha) * x + alpha * out
        # return out[..., :H, :W]
        # 对输出进行裁剪，以恢复到原始尺寸
        return out
    
    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode='reflect')
        return x, h, w




class BasicBlock(nn.Module):
    def __init__(self,input_dim,output_dim):
        super(BasicBlock,self).__init__()
        self.ID = input_dim
        self.conv = nn.Conv2d(in_channels = input_dim,out_channels = output_dim,kernel_size=3,padding=1,stride=1)
        self.relu = nn.ReLU()
    
    def forward(self,x):
        out = self.conv(x)
        out = self.relu(out)
        return torch.cat((x,out),1)

class BasicBlock1(nn.Module):
    def __init__(self,input_dim,output_dim):
        super(BasicBlock1,self).__init__()
        self.ID = input_dim
        self.conv = nn.Conv2d(in_channels = input_dim,out_channels = output_dim,kernel_size=1,padding=0,stride=1)
        self.relu = nn.ReLU()

    def forward(self,x):
        out = self.conv(x)
        out = self.relu(out)
        return torch.cat((x,out),1)


class RDB(nn.Module):
    def __init__(self,nb_layers,input_dim,growth_rate):
        super(RDB,self).__init__()
        self.ID = input_dim
        self.GR = growth_rate
        self.layer = self._make_layer(nb_layers,input_dim,growth_rate)
        self.conv1x1 = nn.Conv2d(in_channels = input_dim+nb_layers*growth_rate,\
                                    out_channels =input_dim,\
                                    kernel_size = 1,\
                                    stride=1,\
                                    padding=0  )
    def _make_layer(self,nb_layers,input_dim,growth_rate):
        layers = []
        for i in range(nb_layers):
  #	    if nb_layers-i>2:
            layers.append(BasicBlock(input_dim+i*growth_rate,growth_rate))
 #           else:
#		layers.append(BasicBlock1(input_dim+i*growth_rate,growth_rate))
        return nn.Sequential(*layers)

    def forward(self,x,true_x=None):
        out = self.layer(x)
        out = self.conv1x1(out) 
        if true_x is not None:
            return out + true_x
        else:
            return out+x




class ResnetBlock(nn.Module):
    """Define a mobile-version Resnet block"""

    def __init__(self, dim):
        super(ResnetBlock, self).__init__()
        
        # self.conv_block = nn.Sequential(
        #     nn.Conv2d(dim, 2 * dim, kernel_size=3, padding=1),
        #     nn.LeakyReLU(negative_slope=0.2, inplace=True),
        #     nn.Conv2d(2 * dim, 2 * dim, kernel_size=3, padding=1),
        #     nn.LeakyReLU(negative_slope=0.2, inplace=True),
        #     nn.Conv2d(2 * dim, dim, kernel_size=3, padding=1),
        #     nn.LeakyReLU(negative_slope=0.2, inplace=True),
        #     nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        # )
 
        self.conv_block = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
        )
 
        # self.conv_block = nn.Sequential(
        #     nn.Conv2d(dim, 2 * dim, kernel_size=3, padding=1),
        #     nn.LeakyReLU(negative_slope=0.2, inplace=True),
        #     nn.Conv2d(2 * dim, 2 * dim, kernel_size=1, padding=0),
        #     nn.LeakyReLU(negative_slope=0.2, inplace=True),
        #     nn.Conv2d(2 * dim, dim, kernel_size=3, padding=1),
        # )
         
    def forward(self, x):
        """Forward function (with skip connections)"""
        out = x + self.conv_block(x)  # add skip connections
        return out




def main():
    
    sr_scale  = 2
    weight_path = 'train_RDN483-bm2_Distillation_INPUT_pro_noVC_mae1k_edge1w_perc0_onlyText_0315_100000.pth'
    output_folder = 'output_detail_tblive_images'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)
    model = RDN(channel=1, growth_rate=48, rdb_number=3)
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
    jpg_files = glob.glob('服装图片/*.jpg')
    png_files = glob.glob('服装图片/*.png')

# 使用itertools.chain将两个列表合并
    lst = list(itertools.chain(jpg_files, png_files))
    lst.sort()
    random.seed(0)
    random.shuffle(lst)
    sample_num = min(len(lst), 1000)
    print(sample_num)

    for img_name in lst:
        
        img = cv2.imread(img_name, cv2.IMREAD_UNCHANGED)
        
        print(img_name)
        if img is None:
            print(f"Could not read image: {img_name}. Skipping this file.")
            # 使用 continue 表示继续下一个循环迭代（假设在循环中运行）
            continue
        
        img_name=img_name.split('/')[-1].split('.')[0]    # 获取保存的文件名
        h,w = img.shape[:2]
        has_alpha = img.shape[2] == 4  # 判断是否有alpha通道
        
        img_ = cv2.resize(img,(int(w*sr_scale),int(h*sr_scale)),interpolation=cv2.INTER_LINEAR)
        
        if has_alpha:
        # 分离YUV通道和Alpha通道
            img_rgb, alpha_channel = img_[:, :, :-1], img_[:, :, -1]
        else:
            img_rgb = img_
        # print(img_.shape)
        img_ = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2YUV)
        inp_y = img_[:,:,:1]
        inp_y = inp_y.reshape(1, 1, inp_y.shape[0], inp_y.shape[1])
        inp_y = np.float32(inp_y / 255.0)
        
        inp_y = torch.from_numpy(inp_y).cuda()
        alpha_ = torch.from_numpy(alpha).cuda()

        out1 =  model(inp_y,alpha_)
        out1 = out1.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        
        img_[:,:,0] = (out1 * 255.0).round().astype(np.uint8)
        output_img = cv2.cvtColor(img_, cv2.COLOR_YUV2RGB)
        print(output_img.shape)
        if has_alpha:
            # 将alpha通道还原
            output_img = cv2.merge((output_img, alpha_channel))
        output_path = f'{output_folder}/{img_name}.png'

        cv2.imwrite(output_path, cv2.cvtColor(output_img,cv2.COLOR_RGB2BGR))
        


if __name__ == '__main__':
    main()