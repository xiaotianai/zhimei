import torch
from cloudsr_arch import CloudSR as CloudSR
# from cloudsr_arch_hz_online import PlainSR, PlainSR_X1P5
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

weight_path = '/mnt/nfs1/hrbai/workspace/CloudSR_Inference/ckpt/cloudsr_v4_model.pth'
export_onnx_file = './onnx/duanshipin720.onnx'

# model = RDNConvert(channel=1, growth_rate=48, rdb_number=3)
    # --scale 1.5  # 720p->1080p
    # --scale 2  # 540p->1080p
# # model = PlainSR(module_nums=12, channel_nums=24, act_type='gelu', scale=2, colors=1)
# model = PlainSR_X1P5(module_nums=12, channel_nums=32, act_type='relu', scale=1.5, colors=1)
model= CloudSR(channel=1, rdn_growth_rate=48, rdn_rdb_number=3, unet_ngf=8, scale=1.5, interpolate_mode='nearest', size_mod=4)
loadnet = torch.load(weight_path)

# model = UNetVEAlqv13_w2d_np(num_in_ch=1, ngf=8)
# loadnet = torch.load('weights/zhimei2_pro_500.pth')

if 'params_ema' in loadnet:
    keyname = 'params_ema'
else:
    keyname = 'params'
        
model.load_state_dict(loadnet[keyname], strict=True)

model.eval()
model.cuda()



dummy_input = torch.randn(1, 1, 1280, 720)    # 720p
# dummy_input = torch.randn(1, 1, 960, 540)    # 540p
dummy_input = dummy_input.cuda()

dynamic_axes = {
    'input': {2: 'height', 3: 'width'},
    'output': {2: 'height', 3: 'width'}
}

torch.onnx.export(
    model,
    dummy_input,
    export_onnx_file,
    opset_version=11,
    verbose=True,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes=dynamic_axes
)
