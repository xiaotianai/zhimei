import torch
# from rdn_483 import RDN as RDN   ## 智美1.3 detail
from lier_arch import RDN as RDN   ## 烈儿宝贝
# from basicvsrpp_arch import BasicVSRPlusPlus
from toy import UNetVEAlqv13_w2d_np
# weight_path = 'tblive1.0_500.pth'
# weight_path = 'model_epoch_2000.pth'    ## 烈儿宝贝
weight_path = 'repair_v1.pth'     ## 智美1.4
# weight_path = 'train_RDN483-bm2_Distillation_INPUT_pro_noVC_mae1k_edge1w_perc0_onlyText_0315_100000.pth'   #  智美1.3
export_onnx_file = 'JD_onnx/tblive_repair.onnx'
# export_onnx_file = 'JD_onnx/tblive_.onnx'

# model = RDN(channel=1, growth_rate=48, rdb_number=3)
model = UNetVEAlqv13_w2d_np()
loadnet = torch.load(weight_path)

# model = UNetVEAlqv13_w2d_np(num_in_ch=1, ngf=8)
# loadnet = torch.load('weights/zhimei2_pro_500.pth')

if 'params_ema' in loadnet:
    keyname = 'params_ema'
else:
    keyname = 'params'
# print(loadnet.keys())
model.load_state_dict(loadnet[keyname], strict=True)
# model.load_state_dict(loadnet, strict=True)
model.eval()
model.cuda()

# transmodel
# dummy_input = torch.randint(0, 256, (1, 1, 1920, 1080)).type(torch.uint8)
dummy_input = torch.randn(1, 1, 1280, 720)
dummy_input = dummy_input.cuda()

alpha = torch.tensor([[0.5]]).cuda()  # 假设 alpha 是个单值
# 将虚拟输入打包成元组
dummy_inputs_tuple = (dummy_input, alpha)
# dummy_inputs_tuple = (dummy_input)
dynamic_axes = {
    'input': {2: 'height', 3: 'width'},
    'output': {2: 'height', 3: 'width'}
}

torch.onnx.export(
    model,
    dummy_inputs_tuple,
    export_onnx_file,
    opset_version=11,
    verbose=True,
    input_names=["input","alpha"],
    # input_names=["input"],
    output_names=["output"],
    dynamic_axes=dynamic_axes
)
