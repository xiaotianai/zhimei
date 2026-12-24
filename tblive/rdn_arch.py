import torch
import torch.nn as nn
import torch.nn.functional as F
# from basicsr.utils.registry import ARCH_REGISTRY
# from .arch_util import pixel_unshuffle


# @ARCH_REGISTRY.register()
class RDN(nn.Module):
    def __init__(self,channel, growth_rate, rdb_number):
        super(RDN, self).__init__()
        self.SFF1 = nn.Conv2d(in_channels=channel, out_channels=growth_rate, kernel_size=3, padding=1, stride=2)
        self.SFF2 = nn.Conv2d(in_channels=growth_rate, out_channels=growth_rate, kernel_size=3, padding=1, stride=2)
        self.RDB1 = RDB(nb_layers=rdb_number, input_dim=growth_rate, growth_rate=growth_rate)
        self.RDB2 = RDB(nb_layers=rdb_number, input_dim=growth_rate, growth_rate=growth_rate)
        self.RDB3 = RDB(nb_layers=rdb_number, input_dim=growth_rate, growth_rate=growth_rate)
        self.GFF1 = nn.Conv2d(in_channels=growth_rate*3, out_channels=growth_rate, kernel_size=1, padding=0)
        self.GFF2 = nn.Conv2d(in_channels=growth_rate, out_channels=growth_rate, kernel_size=3, padding=1)
        self.upconv = nn.ConvTranspose2d(in_channels=growth_rate,out_channels=growth_rate,kernel_size=2,stride=2, padding=0)#,output_padding=1)
        self.upconv2 = nn.ConvTranspose2d(in_channels = growth_rate,out_channels = channel,kernel_size =2,stride=2, padding=0)

    def forward(self, x,alpha):
        # 获取原始尺寸
        b, c, h, w = x.size()
 ## 
        # # 计算需要的padding
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4

        # 对输入进行padding
        x_padded = F.pad(x, (0, pad_w, 0, pad_h),mode='constant', value=0)
        feat = self.SFF1(x_padded)
        # feat = self.SFF1(x)
        feat0 = self.SFF2(feat)
        feat1 = self.RDB1(feat0)
        feat2 = self.RDB2(feat1)
        feat3 = self.RDB3(feat2)
        feat = torch.cat((feat1, feat2, feat3), dim=1)
        feat = self.GFF1(feat)
        feat = self.GFF2(feat)
        feat = feat + feat0
        feat = self.upconv(feat)
        out = self.upconv2(feat)
        
        out = out + x_padded
        
        output= (1-alpha) * x_padded + alpha * out
        # 对输出进行裁剪，以恢复到原始尺寸
        output = output[:, :, :h, :w]
        return output


# @ARCH_REGISTRY.register()
# class RDNConvert(nn.Module):
#     def __init__(self,channel, growth_rate, rdb_number):
#         super(RDNConvert, self).__init__()
#         self.scale = 4
#         self.SFF1 = nn.Conv2d(in_channels=channel, out_channels=growth_rate, kernel_size=3, padding=1, stride=2)
#         self.SFF2 = nn.Conv2d(in_channels=growth_rate, out_channels=growth_rate, kernel_size=3, padding=1, stride=2)
#         self.RDB1 = RDB(nb_layers=rdb_number, input_dim=growth_rate, growth_rate=growth_rate)
#         self.RDB2 = RDB(nb_layers=rdb_number, input_dim=growth_rate, growth_rate=growth_rate)
#         self.RDB3 = RDB(nb_layers=rdb_number, input_dim=growth_rate, growth_rate=growth_rate)
#         self.GFF1 = nn.Conv2d(in_channels=growth_rate*3, out_channels=growth_rate, kernel_size=1, padding=0)
#         self.GFF2 = nn.Conv2d(in_channels=growth_rate, out_channels=growth_rate, kernel_size=3, padding=1)
#         self.upconv = nn.ConvTranspose2d(in_channels=growth_rate,out_channels=growth_rate,kernel_size=2,stride=2, padding=0)#,output_padding=1)
#         self.upconv2 = nn.ConvTranspose2d(in_channels = growth_rate,out_channels = channel,kernel_size =2,stride=2, padding=0)

#     def forward(self, x):
#         # x = (x / 255.).float()
#         # x, h, w = self.mod_pad(x)
#         feat = self.SFF1(x)
#         feat0 = self.SFF2(feat)
#         feat1 = self.RDB1(feat0)
#         feat2 = self.RDB2(feat1)
#         feat3 = self.RDB3(feat2)
#         feat = torch.cat((feat1, feat2, feat3), dim=1)
#         feat = self.GFF1(feat)
#         feat = self.GFF2(feat)
#         feat = feat + feat0
#         feat = self.upconv(feat)
#         out = self.upconv2(feat)
#         out = out + x
#         # out = out[..., :h, :w]
#         return out
    
#     def mod_pad(self, x):
#         _, _, h, w = x.size()
#         pad_h = (self.scale - (h % self.scale)) % self.scale
#         pad_w = (self.scale - (w % self.scale)) % self.scale
#         x = F.pad(x, (0, pad_w, 0, pad_h), 'reflect')
#         return x, h, w
        
        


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

# ##############################################################################################################################
# #                                                                                                                            #
# #                                                   all conv 3x3                                                             #
# #                                                                                                                            #
# ##############################################################################################################################        

# @ARCH_REGISTRY.register()
# class RDN3(nn.Module):
#     def __init__(self, channel, mid_channel, growth_rate, rdb_number):
#         super(RDN3, self).__init__()
#         self.SFF1 = nn.Conv2d(in_channels=channel, out_channels=mid_channel, kernel_size=3, padding=1, stride=2)
#         self.SFF2 = nn.Conv2d(in_channels=mid_channel, out_channels=mid_channel, kernel_size=3, padding=1, stride=2)
#         self.RDB1 = RDB(nb_layers=rdb_number, input_dim=mid_channel, growth_rate=growth_rate)
#         self.RDB2 = RDB(nb_layers=rdb_number, input_dim=mid_channel, growth_rate=growth_rate)
#         self.RDB3 = RDB(nb_layers=rdb_number, input_dim=mid_channel, growth_rate=growth_rate)
#         self.GFF1 = nn.Conv2d(in_channels=mid_channel*3, out_channels=mid_channel, kernel_size=1, padding=0)
#         self.GFF2 = nn.Conv2d(in_channels=mid_channel, out_channels=mid_channel, kernel_size=3, padding=1)
#         self.upconv = nn.ConvTranspose2d(in_channels=mid_channel,out_channels=mid_channel,kernel_size=2,stride=2, padding=0)
#         self.upconv2 = nn.ConvTranspose2d(in_channels = mid_channel,out_channels = channel,kernel_size =2,stride=2, padding=0)

#     def forward(self, x):
#         feat = self.SFF1(x)
#         feat0 = self.SFF2(feat)
#         feat1 = self.RDB1(feat0)
#         feat2 = self.RDB2(feat1)
#         feat3 = self.RDB3(feat2)
#         feat = torch.cat((feat1, feat2, feat3), dim=1)
#         feat = self.GFF1(feat)
#         feat = self.GFF2(feat)
#         feat = feat + feat0
#         feat = self.upconv(feat)
#         out = self.upconv2(feat)
#         return out + x

# ##############################################################################################################################
# #                                                                                                                            #
# #                                                    GhostModule                                                             #
# #                                                                                                                            #
# ##############################################################################################################################

# class GhostModule(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=3, dw_size=3, stride=1, relu=True):
#         super(GhostModule, self).__init__()
#         half_chan = out_channels // 2
#         self.primary_conv = nn.Sequential(  
#             nn.Conv2d(in_channels, half_chan, kernel_size, stride, kernel_size//2, bias=True),
#             nn.ReLU(inplace=True) if relu else nn.Sequential(),
#         )
#         self.cheap_operation = nn.Sequential(
#             nn.Conv2d(half_chan, half_chan, dw_size, 1, dw_size//2, bias=True),
#             nn.ReLU(inplace=True) if relu else nn.Sequential(),
#         )
      
#     def forward(self, x):
#         x1 = self.primary_conv(x)
#         x2 = self.cheap_operation(x1)
#         out = torch.cat([x1, x2], dim=1)
#         return out

        
# class GhostBasicBlock(nn.Module):
#     def __init__(self, input_dim, output_dim):
#         super(GhostBasicBlock, self).__init__()
#         self.module = GhostModule(in_channels=input_dim, out_channels=output_dim)
    
#     def forward(self,x):
#         out = self.module(x)
#         return torch.cat((x, out), dim=1)


# class GhostRDB(nn.Module):
    
#     def __init__(self, nb_layers, input_dim, growth_rate):
#         super(GhostRDB,self).__init__()        
#         layers = []
#         inp_chan = input_dim
#         for _ in range(nb_layers):
#             layers.append(GhostBasicBlock(inp_chan, growth_rate))
#             inp_chan += growth_rate
#         layers.append(GhostModule(inp_chan, input_dim))
        
#         self.layer = nn.Sequential(*layers)

#     def forward(self, x):
#         out = self.layer(x)
#         return out + x


# # not friendly to TensorRT
# @ARCH_REGISTRY.register()
# class GhostRDN(nn.Module):
#     def __init__(self, channel, growth_rate, rdb_number):
#         super(GhostRDN, self).__init__()
#         self.head = GhostModule(in_channels=channel * 16, out_channels=growth_rate, relu=False)
        
#         self.RDB1 = GhostRDB(nb_layers=rdb_number, input_dim=growth_rate, growth_rate=growth_rate)
#         self.RDB2 = GhostRDB(nb_layers=rdb_number, input_dim=growth_rate, growth_rate=growth_rate)
#         self.RDB3 = GhostRDB(nb_layers=rdb_number, input_dim=growth_rate, growth_rate=growth_rate)
        
#         self.body = nn.Sequential(
#             GhostModule(in_channels=growth_rate*3, out_channels=growth_rate),
#             GhostModule(in_channels=growth_rate, out_channels=growth_rate, relu=False)
#         )
#         self.upsample = nn.Sequential(
#             nn.UpsamplingBilinear2d(scale_factor=4),
#             GhostModule(in_channels=growth_rate, out_channels=growth_rate),
#             nn.Conv2d(in_channels=growth_rate, out_channels=channel, kernel_size=3, padding=1)
#         )

#     def forward(self, x):
#         feat = pixel_unshuffle(x, scale=4)
#         feat0 = self.head(feat)
#         feat1 = self.RDB1(feat0)
#         feat2 = self.RDB2(feat1)
#         feat3 = self.RDB3(feat2)
#         feat = torch.cat((feat1, feat2, feat3), dim=1)
#         feat = self.body(feat)
#         feat = feat + feat0
#         out = self.upsample(feat)
#         return out + x