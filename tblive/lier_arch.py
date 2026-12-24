import torch
import torch.nn as nn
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
        self.upconv = nn.ConvTranspose2d(in_channels=growth_rate,out_channels=growth_rate,kernel_size=2,stride=2, padding=0)#,output_padding=1)
        self.upconv2 = nn.ConvTranspose2d(in_channels = growth_rate,out_channels = channel,kernel_size =2,stride=2, padding=0)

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
        
        # 获取原始尺寸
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
        f_conv2 = self.clip_out(f_conv2,x)
        out = 0.2*f_conv2+0.8*x
        out = (1-alpha) * x +alpha * out
        return out
        
class BasicBlock(nn.Module):
    def __init__(self,input_dim, output_dim):
        super(BasicBlock,self).__init__()
        self.conv = nn.Conv2d(in_channels=input_dim, out_channels=output_dim, kernel_size=3, padding=1, stride=1)
        self.relu = nn.ReLU()
    
    def forward(self,x):
        out = self.conv(x)
        out = self.relu(out)
        return torch.cat((x, out), dim=1)


class RDB(nn.Module):
    def __init__(self,nb_layers,input_dim,growth_rate):
        super(RDB,self).__init__()
        layers = []
        inp_chan = input_dim
        for _ in range(nb_layers):
            layers.append(BasicBlock(inp_chan, growth_rate))
            inp_chan += growth_rate
        self.layer = nn.Sequential(*layers)
        self.conv1x1 = nn.Conv2d(inp_chan, input_dim, kernel_size=1, padding=0)
        
    def forward(self, x):
        out = self.layer(x)
        out = self.conv1x1(out) 
        return out + x