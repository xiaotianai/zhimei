import torch
import torch.nn as nn
import torch.nn.functional as F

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

        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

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


    def forward(self, x):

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
        # out = x + 0.6*x5
        out = x + x5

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

    def forward(self,x):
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
        #f_upscale = self.pixelshuffle(f_upconv)
        #f_conv2 = self.conv2(f_upscale)
        f_conv2 = self.upconv2(f_upconv)
        return f_conv2+x
