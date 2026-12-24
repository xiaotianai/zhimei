import torch
from mdl import MDL

# 初始化trt模型，指定动态输入最大shape
# （重要）必须按照模型内binding顺序
batch_size = 1
max_shapes = [
            # 输入shape
    (batch_size, 1, 1920, 1920),
    (batch_size, 1, 1920, 1920),
            # 输出shape
    (batch_size, 1, 1920, 1920)
]
engine_path = "/home/admin/tianlang/TensorRT-8.6.1.6/bin/repairsr_1920x1920_t4.trtmodel"
model = MDL(engine_path, profiles_max_shapes=max_shapes)

# 推理
#（重要）输入dtype要与模型对齐
batch_size = 1
pixel_values = torch.randn((batch_size, 1, 1920, 1920), dtype=torch.float32)
pixel_mask = torch.ones((batch_size, 1, 1920, 1920), dtype=torch.float32)

inputs_np = [
    pixel_values.detach().cpu().numpy(),
    pixel_mask.detach().cpu().numpy()
]
trt_out = model(inputs_np)
print(trt_out)