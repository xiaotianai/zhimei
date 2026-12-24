import torch   
from zhimei_archs.rrdbnet_arch_60G import RRDBNet_60G
from zhimei_archs.unet_arch import UNetVEAlqv13_w2d_np
from zhimei_archs.rdn_arch import RDN


# 初代锐化     IS_OTHER
# model = RDN(channel=1,growth_rate=16,rdb_number=3)
# model_path = "zhimei.pth"

# 三分屏     IS_THREE
# model = RRDBNet_60G(num_in_ch=1,num_out_ch=1,num_feat=32,num_block=3,num_grow_ch=16,scale=2)
# model_path = "three_video_enahnce_model_60G.pth"

# # 二代detail   IS_OTHER_PRO
model = UNetVEAlqv13_w2d_np(num_in_ch=1,ngf=8)
model_path = "zhimei_pro_video_enhance_model.pth"

# # 二代deblur    DEBLUR
# model = UNetVEAlqv13_w2d_np(num_in_ch=1,ngf=8)
# model_path = "zhimei_deblur_video_enhance_model.pth"
model_path = './pth_model/' + model_path

loadnet = torch.load(model_path)
if 'params_ema' in loadnet:
    keyname = 'params_ema'
    model.load_state_dict(loadnet[keyname], strict=True)
elif 'params' in loadnet:
    keyname = 'params'
    model.load_state_dict(loadnet[keyname], strict=True)
else:
    model.load_state_dict(loadnet, strict=True)
model.eval()
model.cuda()

# weight_path = '/mnt/nfs2/tianlang/tblive/zhimei_deblur_video_enhance_model.pth'     ## 智美1.4
# weight_path = '/mnt/nfs2/tianlang/tblive/train_RDN483-bm2_Distillation_INPUT_pro_noVC_mae1k_edge1w_perc0_onlyText_0315_100000.pth'   #  智美1.3
export_onnx_file = 'onnx/jd.onnx'





# transmodel
dummy_input = torch.randint(0, 256, (1, 1, 1920, 1080), dtype=torch.uint8)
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
    opset_version=16,
    verbose=True,
    input_names=["input","alpha"],
    # input_names=["input"],
    output_names=["output"],
    dynamic_axes=dynamic_axes
)
