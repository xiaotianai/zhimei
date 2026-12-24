import torch
import torch.nn as nn
import torch.nn.init as init
import math
import torch.nn.functional as F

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

    def forward(self,x,alpha):
        
        x = x.to(torch.float32)/ 255.0
        b, c, h, w = x.size()
        # # 计算需要的padding
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        # 对输入进行padding
        x_padded = F.pad(x, (0, pad_w, 0, pad_h),mode='constant', value=0)
        f_ = self.SFF1(x_padded)
        f_0 = self.SFF2(f_)
        f_1 = self.RDB1(f_0)
        f_2 = self.RDB2(f_1)
        f_3 = self.RDB3(f_2)
        f_D = torch.cat((f_1,f_2,f_3),1)
        f_1x1 = self.GFF1(f_D)
        f_GF = self.GFF2(f_1x1)
        f_DF = f_GF + f_0
        f_upconv = self.upconv(f_DF)
        #f_upscale = self.pixelshuffle(f_upconv)
        #f_conv2 = self.conv2(f_upscale)
        f_conv2 = self.upconv2(f_upconv)
        out = (f_conv2+x_padded) * alpha + x_padded * (1-alpha)
        out = out[:, :, :h, :w]
        # 确保输出在 0 和 1 之间
        # out = torch.clamp(out, 0, 1)
        out = torch.clamp(out * 255.0, 0, 255).to(torch.uint8)
        return out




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

