import torch
from torch import nn as nn
from torch.nn import functional as F

from basicsr.utils.registry import ARCH_REGISTRY
from .arch_util import default_init_weights, make_layer, pixel_unshuffle


class ResidualDenseBlock(nn.Module):
    """Residual Dense Block.

    Used in RRDB block in ESRGAN.

    Args:
        num_feat (int): Channel number of intermediate features.
        num_grow_ch (int): Channels for each growth.
    """

    def __init__(self, num_feat=64, num_grow_ch=32):
        super(ResidualDenseBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        # self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        # self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_feat, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        # initialization
        # default_init_weights([self.conv1, self.conv2, self.conv3, self.conv4, self.conv5], 0.1)
        default_init_weights([self.conv1, self.conv2, self.conv3, self.conv4], 0.1)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        # x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        # x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        x4 = self.conv4(torch.cat((x, x1, x2, x3), 1))
        # Emperically, we use 0.2 to scale the residual for better performance
        return x4 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block.

    Used in RRDB-Net in ESRGAN.

    Args:
        num_feat (int): Channel number of intermediate features.
        num_grow_ch (int): Channels for each growth.
    """

    def __init__(self, num_feat, num_grow_ch=32):
        super(RRDB, self).__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        # self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        # out = self.rdb3(out)
        # Emperically, we use 0.2 to scale the residual for better performance
        return out * 0.2 + x


@ARCH_REGISTRY.register()
class RRDBNet_60G(nn.Module):
    """Networks consisting of Residual in Residual Dense Block, which is used
    in ESRGAN.

    ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks.

    We extend ESRGAN for scale x2 and scale x1.
    Note: This is one option for scale 1, scale 2 in RRDBNet.
    We first employ the pixel-unshuffle (an inverse operation of pixelshuffle to reduce the spatial size
    and enlarge the channel size before feeding inputs into the main ESRGAN architecture.

    Args:
        num_in_ch (int): Channel number of inputs.
        num_out_ch (int): Channel number of outputs.
        num_feat (int): Channel number of intermediate features.
            Default: 64
        num_block (int): Block number in the trunk network. Defaults: 23
        num_grow_ch (int): Channels for each growth. Default: 32.
    """

    def __init__(self, num_in_ch, num_out_ch, scale=4, num_feat=64, num_block=23, num_grow_ch=32):
        super(RRDBNet_60G, self).__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = make_layer(RRDB, num_block, num_feat=num_feat, num_grow_ch=num_grow_ch)
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        # upsample
        # self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        # self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        # self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        # self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        # self.conv_up1_new = nn.Conv2d(num_feat, num_feat//2, 3, 1, 1)
        # self.conv_up2_new = nn.Conv2d(num_feat//2, num_feat//4, 3, 1, 1)
        # self.conv_hr_new = nn.Conv2d(num_feat//4, num_feat//4, 3, 1, 1)
        # self.conv_down1_new = nn.Conv2d(num_feat//4, num_feat//4, 3, 2, 1)
        # self.conv_lr_new = nn.Conv2d(num_feat//4, num_feat//8, 3, 1, 1)
        # self.conv_last_new = nn.Conv2d(num_feat//8, num_out_ch, 3, 1, 1)

        self.conv_up1_v3 = nn.Conv2d(num_feat, num_feat//2, 3, 1, 1)
        self.conv_hr_v3 = nn.Conv2d(num_feat//2, num_feat//4, 3, 1, 1)
        self.conv_last_v3 = nn.Conv2d(num_feat//4, num_out_ch, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x, alpha):
        x = x.to(torch.float32)/ 255.0
        b, c, h, w = x.size()
        # # 计算需要的padding
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        # 对输入进行padding
        x_padded = F.pad(x, (0, pad_w, 0, pad_h),mode='constant', value=0)
        if self.scale == 2:
            feat = pixel_unshuffle(x_padded, scale=2)
        elif self.scale == 1:
            feat = pixel_unshuffle(x_padded, scale=4)
        else:
            feat = x_padded
        feat = self.conv_first(feat)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        # upsample
        # feat = self.lrelu(self.conv_up1_new(F.interpolate(feat, scale_factor=2, mode='nearest')))
        # feat = self.lrelu(self.conv_up2_new(F.interpolate(feat, scale_factor=2, mode='nearest')))
        # feat = self.lrelu(self.conv_hr_new(feat))
        # feat = self.lrelu(self.conv_down1_new(feat))
        # feat = self.lrelu(self.conv_lr_new(feat))
        # out = self.conv_last_new(feat)
        feat = self.lrelu(self.conv_up1_v3(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_hr_v3(feat))
        out = self.conv_last_v3(feat)
        
        out = alpha * out + (1-alpha) * x_padded
        out = out[:, :, :h, :w]
        # 确保输出在 0 和 1 之间
        # out = torch.clamp(out, 0, 1)
        # out = (out * 255.0).to(torch.uint8)
        out = torch.clamp(out * 255.0, 0, 255).to(torch.uint8)
        # resize x1
        # out = F.interpolate(out, scale_factor=0.5, mode='bilinear')
        return out
