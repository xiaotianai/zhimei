import onnx
import torch
from onnx2torch import convert
import numpy as np

# Path to ONNX model
onnx_model_path = "tblive/onnx/sr_1.1.onnx"
# You can pass the path to the onnx model to convert it or...
torch_model_1 = convert(onnx_model_path)

# # Or you can load a regular onnx model and pass it to the converter
# onnx_model = onnx.load(onnx_model_path)
# torch_model_2 = convert(onnx_model)

import onnxruntime as ort

# Create example data
x = torch.ones((1, 1, 224, 224))

out_torch = torch_model_1(x)

ort_sess = ort.InferenceSession(onnx_model_path)
outputs_ort = ort_sess.run(None, {"input": x.numpy()})
print(outputs_ort)
# Check the Onnx output against PyTorch
print(torch.max(torch.abs(torch.from_numpy(outputs_ort[0]) - out_torch.detach().cpu())).item())
print(np.allclose(outputs_ort, out_torch.detach().numpy(), atol=1.0e-7))

torch.save(torch_model_1, "model.pt")

print(torch_model_1)