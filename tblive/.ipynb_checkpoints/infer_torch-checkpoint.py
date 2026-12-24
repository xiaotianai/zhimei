import torch
import numpy as np
from toy import UNetVEAlqv13_w2d_np
import cv2
import os
class InferTorch:

    def __init__(self, weight_path: str):
        self.model = UNetVEAlqv13_w2d_np()
        weight = self.unpack(weight_path)
        self.model.load_state_dict(weight, strict=True)
        self.model.eval()
        self.model.cuda()

    def unpack(self, weight_path: str) -> dict[str, torch.Tensor]:
        loadnet = torch.load(weight_path)
        if "params_ema" in loadnet:
            keyname = "params_ema"
        else:
            keyname = "params"
        return loadnet[keyname]

    @torch.no_grad()
    def __call__(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:

        alpha = inputs['alpha']
        alpha = torch.from_numpy(alpha).cuda()

        y_in = inputs['input']
        y_in = torch.from_numpy(y_in).cuda()

        y_out = self.model(y_in, alpha)

        ret = {
            'output': y_out.cpu().numpy()
        }

        return ret


if __name__ == '__main__':

    weight_path = 'repair_v1.pth'
    processor = InferTorch(weight_path)
    
    # 指定要处理的文件夹路径
    folder_path = '美颜超分测试'

    # 获取文件夹中的所有文件名
    filenames = os.listdir(folder_path)

    img = np.random.randint(0, 255, (1, 1, 1920, 1080))
    img = np.float32(img / 255.)

    alpha = np.ones((1,1), dtype='float32')

    inputs = { 'input': img, 'alpha': alpha }
    outputs = processor(inputs).get('output')
    print(img.mean(), outputs.mean())

    inputs = { 'input': img, 'alpha': alpha * 0.5 }
    outputs = processor(inputs).get('output')
    print(img.mean(), outputs.mean())

