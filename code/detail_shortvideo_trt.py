import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt
import os
import cv2
import itertools
import glob
from typing import List, Dict
import time
assert trt.__version__ == '8.6.1'
TRT_LOGGER = trt.Logger(trt.Logger.ERROR)

def load_engine(path):
    with open(path, 'rb') as f, trt.Runtime(TRT_LOGGER) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    return engine


def get_input_tensor_names(engine: trt.ICudaEngine) -> List[str]:
    input_tensor_names = []
    for binding in engine:
        if engine.get_tensor_mode(binding) == trt.TensorIOMode.INPUT:
            input_tensor_names.append(binding)
    return input_tensor_names


def get_output_tensor_names(engine: trt.ICudaEngine) -> List[str]:
    output_tensor_names = []
    for binding in engine:
        if engine.get_tensor_mode(binding) == trt.TensorIOMode.OUTPUT:
            output_tensor_names.append(binding)
    return output_tensor_names


class OutputAllocator(trt.IOutputAllocator):
    def __init__(self):
        # print("[MyOutputAllocator::__init__]")
        super().__init__()
        self.buffers = {}
        self.shapes = {}

    def reallocate_output(self, tensor_name: str, memory: int, size: int, alignment: int) -> int:
        # print("[MyOutputAllocator::reallocate_output] TensorName=%s, Memory=%s, Size=%d, Alignment=%d" % (tensor_name, memory, size, alignment))
        if tensor_name in self.buffers:
            del self.buffers[tensor_name]

        address = cuda.mem_alloc(size)
        self.buffers[tensor_name] = address
        return int(address)

    def notify_shape(self, tensor_name: str, shape: trt.Dims):
        # print("[MyOutputAllocator::notify_shape] TensorName=%s, Shape=%s" % (tensor_name, shape))
        self.shapes[tensor_name] = tuple(shape)


class InferTRT:
    def __init__(self, engine_path: str):
        # # 选择第一个可用的 GPU 设备
        # device = cuda.Device(0)
        # # 将所选设备设置为当前活动的上下文
        # self.cuda_context = device.make_context()
        # self.cuda_context.push()

        self.engine = load_engine(engine_path)
        self.output_allocator = OutputAllocator()
        # create execution context
        self.context = self.engine.create_execution_context()
        # get input and output tensor names
        self.input_tensor_names = get_input_tensor_names(self.engine)
        self.output_tensor_names = get_output_tensor_names(self.engine)
        # create stream
        self.stream = cuda.Stream()
        # Create a CUDA events
        self.start_event = cuda.Event()
        self.end_event = cuda.Event()

    # def __del__(self):
    #     self.cuda_context.pop()

    def get_last_inference_time(self):
        return self.start_event.time_till(self.end_event)

    def __call__(self, inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        inference process:
        1. create execution context
        2. set input shapes
        3. allocate memory
        4. copy input data to device
        5. run inference on device
        6. copy output data to host and reshape
        """
        inputs = [inputs.get(name) for name in self.input_tensor_names]

        # set input shapes, the output shapes are inferred automatically
        for name, arr in zip(self.input_tensor_names, inputs):
            self.context.set_input_shape(name, arr.shape)

        buffers_host = []
        buffers_device = []
        # copy input data to device
        for name, arr in zip(self.input_tensor_names, inputs):
            host = cuda.pagelocked_empty(arr.shape, dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
            device = cuda.mem_alloc(arr.nbytes)

            host[:] = arr
            cuda.memcpy_htod_async(device, host, self.stream)
            buffers_host.append(host)
            buffers_device.append(device)
        # set input tensor address
        for name, buffer in zip(self.input_tensor_names, buffers_device):
            self.context.set_tensor_address(name, int(buffer))
        # set output tensor allocator
        for name in self.output_tensor_names:
            self.context.set_tensor_address(name, 0) # set nullptr
            self.context.set_output_allocator(name, self.output_allocator)
        # The do_inference function will return a list of outputs

        # Record the start event
        self.start_event.record(self.stream)
        # Run inference.
        start = time.time()
        
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        print('处理时间',time.time()-start)
        # Record the end event
        self.end_event.record(self.stream)

        # self.memory.copy_to_host()

        output_buffers = {}
        for name in self.output_tensor_names:
            arr = cuda.pagelocked_empty(self.output_allocator.shapes[name], dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
            cuda.memcpy_dtoh_async(arr, self.output_allocator.buffers[name], stream=self.stream)
            output_buffers[name] = arr

        # Synchronize the stream
        self.stream.synchronize()

        return output_buffers

def main():
    
    sr_scale = 1
    engine_path = '/home/tianlang.12/tianlang/TensorRT-8.6.1.6/bin/repair.trtmodel'
    output_folder = 'output_daogou_repair_trt_images'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder, exist_ok=True)
    processor = InferTRT(engine_path)
    alpha = np.ones((1,1), dtype='float32')
    png_files = glob.glob('daogou_frames/*.png')

# 使用itertools.chain将两个列表合并
    lst = list(itertools.chain([], png_files))

    # lst = glob.glob('/mnt/nfs0/tianlang/tianlang/datasets/1128-4k/*.jpg')
    lst.sort()
    sample_num = min(len(lst), 1000)
    # print(sample_num)

    # scale = sr_scale
    for img_name in lst:
        
        img = cv2.imread(img_name)
        # print(img_name)
        if img is None:
            print(f"Could not read image: {img_name}. Skipping this file.")
            # 使用 continue 表示继续下一个循环迭代（假设在循环中运行）
            continue
        # �取图片的尺寸
        height, width, _ = img.shape
        
        # 检查宽度和高度是否大于等于4000，并相应调整放大倍数
        if width >= 4000 or height >= 4000:
            sr_scale = 1  # 放大为1.5  
        
        img = cv2.resize(img,(int(width*sr_scale),int(height*sr_scale)),interpolation=cv2.INTER_LINEAR)
        
        
        height_sr, width_sr, _ = img.shape
        
        # 定义一个函数来计算填充的值
        def get_padding(value):
            return (16 - value % 16) if value % 16 != 0 else 0

        # 计算所需的高度和宽度的填充值
        pad_height = get_padding(height_sr)
        pad_width = get_padding(width_sr)
        


        # �取图片的尺寸是16的整数倍
        img_16 = cv2.copyMakeBorder(img, 0, pad_height, 0, pad_width, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        # print('*****************img16',img_16.shape)
        # img_16 = cv2.resize(img_16,(int(width_sr * sr_scale),int(height_sr * sr_scale)), interpolation=cv2.INTER_LINEAR)
        
        img_name = img_name.split('/')[-1].split('.')[0]    # 获取保存的文件名
        img_ = cv2.cvtColor(img_16, cv2.COLOR_BGR2YUV)
        
        # print('*****************img_',img_.shape)

        inp_y = img_[:,:,:1]
        inp_y = inp_y.reshape(1, 1, inp_y.shape[0], inp_y.shape[1])
        inp_y = np.float32(inp_y / 255.0)

        inputs = {
            'alpha': alpha * 1 ,      # 强度参数
            'input': inp_y,
        }

        out1 = processor(inputs).get('output')
        out1 = np.clip(out1, 0, 1)

        img_[:,:,0] = (out1 * 255.0).round().astype(np.uint8)
        # �取图片的尺寸是16的整数倍
        img_ = img_[:height_sr,:width_sr,:]
        # print(img_.shape)
        
        output_img = cv2.cvtColor(img_, cv2.COLOR_YUV2RGB)
        output_path = f'{output_folder}/{img_name}.png'

        cv2.imwrite(output_path, cv2.cvtColor(output_img,cv2.COLOR_RGB2BGR))
        


if __name__ == '__main__':
    main()


