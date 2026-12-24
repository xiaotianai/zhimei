import torch
from torch.onnx import *
from torchvision.ops.deform_conv import DeformConv2d
from basicsr.archs.basicvsrpp_arch_padding_multiinput import BasicVSRPlusPlus_each
import onnx
import os
import onnxruntime as ort
import numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
export_onnx_file = './onnx/shixu_jd.onnx'
@torch.onnx.symbolic_helper.parse_args("v", "v", "v", "v", "v", "i", "i", "i", "i", "i", "i", "i", "i", "b")
def symbolic_deform_conv2d_forward(g,
                                   input,
                                   weight,
                                   offset,
                                   mask,
                                   bias,
                                   stride_h,
                                   stride_w,
                                   pad_h,
                                   pad_w,
                                   dil_h,
                                   dil_w,
                                   n_weight_grps,
                                   n_offset_grps,
                                   use_mask):
    if n_weight_grps != 1 or not use_mask:
        raise NotImplementedError()
    return g.op("custom::ModulatedDeformConv2d", input, offset, mask, weight, bias, stride_i=[stride_h, stride_w],
                padding_i=[pad_h, pad_w], dilation_i=[dil_h, dil_w], deformable_group_i=n_offset_grps, group_i = 1,
                activation_type_i=-1, alpha_f=0.0, beta_f=0.0)


# Register custom symbolic function
torch.onnx.register_custom_op_symbolic("torchvision::deform_conv2d", symbolic_deform_conv2d_forward, 16)


model = BasicVSRPlusPlus_each(mid_channels=32, num_blocks=16, spynet_path='spynet_sintel_final-3d2a1287.pth')
model_path = 'shixu.pth'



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

dummy_input1 = torch.randint(0, 256, (1, 1, 555, 555), dtype=torch.uint8).cuda()
dummy_input2 = torch.randint(0, 256, (1, 1, 555, 555), dtype=torch.uint8).cuda()
dummy_input3 = torch.randint(0, 256, (1, 1, 555, 555), dtype=torch.uint8).cuda()
dummy_input4 = torch.randint(0, 256, (1, 1, 555, 555), dtype=torch.uint8).cuda()
dummy_input5 = torch.randint(0, 256, (1, 1, 555, 555), dtype=torch.uint8).cuda()
alpha = torch.tensor([[0.5]]).cuda()  # 假设 alpha 是个单值

dummy_inputs_tuple = (dummy_input1, dummy_input2, dummy_input3, dummy_input4, dummy_input5, alpha)

dynamic_axes = {
    'input1': {0 : 'batch_size', 2: 'height', 3: 'width'},
    'input2': {0 : 'batch_size', 2: 'height', 3: 'width'},
    'input3': {0 : 'batch_size', 2: 'height', 3: 'width'},
    'input4': {0 : 'batch_size', 2: 'height', 3: 'width'},
    'input5': {0 : 'batch_size', 2: 'height', 3: 'width'},
    'alpha': {0 : 'batch_size'},
    'output1': {0 : 'batch_size', 2: 'height', 3: 'width'},
    'output2': {0 : 'batch_size', 2: 'height', 3: 'width'},
    'output3': {0 : 'batch_size', 2: 'height', 3: 'width'},
    'output4': {0 : 'batch_size', 2: 'height', 3: 'width'},
    'output5': {0 : 'batch_size', 2: 'height', 3: 'width'},
}

input_names= ['input1','input2','input3','input4','input5','alpha']
output_names= ['output1','output2','output3','output4','output5']

torch.onnx.export(
    model,
    dummy_inputs_tuple,
    export_onnx_file,
    opset_version=16,
    verbose=True,
    # input_names=["input","alpha"],
    input_names = input_names,
    output_names = output_names,
    dynamic_axes = dynamic_axes
)


