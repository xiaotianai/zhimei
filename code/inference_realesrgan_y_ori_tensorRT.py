import argparse
import cv2
import glob
import math
import numpy as np
import os
import torch
from path import Path
from torch.nn import functional as F
from collections import OrderedDict 
import sys
import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt
from typing import List, Dict
assert trt.__version__ == '8.6.1'
TRT_LOGGER = trt.Logger(trt.Logger.ERROR)
from path import Path
sys.path.append('basicsr') 

from basicsr.archs.basicvsrpp_arch_padding import BasicVSRPlusPlus


import tensorrt as trt
# from cuda import cudart
# import common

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
            # print(arr)     # cuda 0
            # print(host)    # cpu
            host[:] = arr.cpu()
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
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        # Record the end event
        self.end_event.record(self.stream)

        # self.memory.copy_to_host()

        output_buffers = {}
        # print(self.output_tensor_names)     ## KeyError: 'output'
        for name in self.output_tensor_names:
            arr = cuda.pagelocked_empty(self.output_allocator.shapes[name], dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
            cuda.memcpy_dtoh_async(arr, self.output_allocator.buffers[name], stream=self.stream)
            output_buffers[name] = arr

        # Synchronize the stream
        self.stream.synchronize()

        return output_buffers



def main(args):
    logger = trt.Logger(trt.Logger.ERROR)
    trt.init_libnvinfer_plugins(logger, namespace="")

    video_path = args.input_dir_single
    video_org = video_path.split("/")[-1]
    video_name = video_org
    print("video_org:",video_org)
    in_yuv = ".".join(video_path.split(".")[:-1])+".yuv"
    in_mp4 = video_path
    video = cv2.VideoCapture(in_mp4)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps  = video.get(cv2.CAP_PROP_FPS)
    upsampler = RealESRGANer(scale=args.scale, model_path=args.model_path, tile=args.tile, tile_pad=args.tile_pad, pre_pad=args.pre_pad, network=args.network)
           
   
       
    os.makedirs('{}/'.format(args.output_dir), exist_ok=True)
    
    cmd = 'ffmpeg -i {} -vsync 0 -pix_fmt yuv420p  -y {}'.format(video_path, in_yuv)

    if not os.path.exists(in_yuv):
        print(cmd)
        os.system(cmd)

    iteration = args.model_path.split("_")[-1].split(".")[0]
    
    # out_yuv = os.path.join(args.output_dir,".".join(video_name.split(".")[:-1])+"_{}.yuv".format(iteration))
    out_yuv = os.path.join(args.output_dir,".".join(video_name.split(".")[:-1])+".yuv")
    f = open(in_yuv, 'rb')
    f_out = open(out_yuv, 'wb')
    num_bytes_frame = int(width * height * 3 / 2)
    Y_bytes_frame = width * height
    U_bytes_frame = int(width * height * 5 / 4)
    V_bytes_frame = int(width * height * 3 / 2)
    count=0

    num_frames = 1 #deal 
    while True:
        frame_batch_y=[]
        frame_batch_ori=[]
        for _ in range(num_frames):
         
            frame = f.read(num_bytes_frame)
            if len(frame) == 0:
                break
            y_channel = frame[:width * height]
            frame_batch_y.append(y_channel)
            frame_batch_ori.append(np.frombuffer(frame, dtype=np.uint8))
    
        if not frame_batch_ori:  # 如果没有更多帧，退出循环
            break

        frames = np.frombuffer(b''.join(frame_batch_y), dtype=np.uint8)

        
        frames = frames.reshape(1,-1, 1,height, width)  # (1，-1, 1,height, width) 适应多帧形状
        
        # d'pa
        # pad_height = (4 - frames.shape[3] % 4) % 4
        # pad_width = (4 - frames.shape[4] % 4) % 4
        # if pad_height > 0 or pad_width > 0:
        #     frames = np.pad(frames, ((0, 0), (0, 0), (0, pad_height), (0, pad_width)), mode='constant')

        frames = frames / 255.0  # 归一化
  
        upsampler.pre_process(frames)
        
        upsampler.process()

        output_img = upsampler.post_process()

        output_img = np.array(output_img)

        output_img = torch.tensor(output_img)
        output_img = output_img.data.float().cpu().clamp_(0, 1).numpy()
       
        output_img = np.squeeze(output_img)
      
        # if pad_height > 0 or pad_width > 0:
        #     if len(output_img.shape)==3:
        #         output_img = output_img[:, :height, :width]  # 使用原始尺寸去掉 padding
        #     if len(output_img.shape)==2:
        #         output_img = output_img[:height, :width]

        Yd = (output_img * 255.0).round().astype(np.uint8)

        if len(Yd.shape)==3:
            # for i in range(Yd.shape[0]):
            for i in range(len(frame_batch_ori)):
                a = frame_batch_ori[i].copy()  # 确保使用的是对应帧
                a[:Y_bytes_frame] = Yd[i].reshape(-1)
                f_out.write(a.tobytes())
        else:
            Yd=np.expand_dims(Yd,axis=0)
            for i in range(Yd.shape[0]):
                a = frame_batch_ori[i].copy()  # 确保使用的是对应帧
                a[:Y_bytes_frame] = Yd[i].reshape(-1)
                f_out.write(a.tobytes())

    f.close()
    f_out.close()


    os.system("rm -f {}".format(in_yuv))
    
    out_mp4 = out_yuv.replace(".yuv",".mp4")
    crf = 19
    fps = 25
    command =  'ffmpeg -f rawvideo -pixel_format yuv420p -video_size {}x{} -i {} -vf format=rgb24 -c:v libx264 -crf:v {:.2f} -pix_fmt yuv420p -r:v {:.3f} -f mp4 -y {}'.format(width, height, out_yuv, crf, fps, out_yuv.replace(".yuv",".mp4"))
    os.system(command)
    print(command)


    os.system("rm -f {}".format(out_yuv))


class RealESRGANer():

    def __init__(self, scale, model_path, tile=0, tile_pad=10, pre_pad=10, network="RRDBNet"):
        self.scale = scale
        self.tile_size = tile
        self.tile_pad = tile_pad
        self.pre_pad = pre_pad
        self.mod_scale = None

        # initialize model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # if network == 'RDN_483':
        #     model = BasicVSRPlusPlus(mid_channels=32, num_blocks=16)
        # loadnet = torch.load(model_path)
        # if 'params_ema' in loadnet:
        #     keyname = 'params_ema'
        # else:
        #     keyname = 'params'
        # model.load_state_dict(loadnet[keyname], strict=True)   
        # # model.load_state_dict(loadnet, strict=True)

        # model.eval()
        # self.model = model.to(self.device)

    def pre_process(self, img):
        # img = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
        img = torch.from_numpy(img).float()
        # self.img = img.unsqueeze(0).to(self.device)
        self.img = img.to(self.device)
    def process(self):
        
        processor = InferTRT('/home/tianlang.12/tianlang/TensorRT-8.6.1.6/bin/repair.trtmodel')
        # print(self.img.shape)
        inputs = { 'input': self.img}
        self.output = processor(inputs).get('output')
        print(self.output.shape)
        # self.output = trt_infer.infer(self.img.cpu().numpy())

    def post_process(self):
        # remove extra pad
        if self.mod_scale is not None:
            _, _, h, w = self.output.size()
            self.output = self.output[:, :, 0:h - self.mod_pad_h * self.scale, 0:w - self.mod_pad_w * self.scale]
        # remove prepad
        if self.pre_pad != 0:
            _, _, h, w = self.output.size()
            self.output = self.output[:, :, 0:h - self.pre_pad * self.scale, 0:w - self.pre_pad * self.scale]
        return self.output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, default='/home/tianlang.12/tianlang/', help='Input image or folder')
    parser.add_argument('--model_path',type=str,default='/mnt/nfs0/wuchengbin/xuqian/net_g_70000.pth',help='Path to the pre-trained model')
    parser.add_argument('--model_path_1',type=str,default='experiments/pretrained_models/Deartifact_SRDeblur_UNet/DnUNet_8_1_4_3_tv_0_dot_1_ver50_epoch_59.pth',help='Path to the pre-trained model')
    parser.add_argument('--model_path_2',type=str,default='experiments/pretrained_models/Deartifact_SRDeblur_UNet/DIDNSuper_n_12_b_2_epoch_59.pth',help='Path to the pre-trained model')
    parser.add_argument('--scale', type=int, default=4, help='Upsample scale factor')
    parser.add_argument('--suffix', type=str, default='out', help='Suffix of the restored image')
    parser.add_argument('--tile', type=int, default=0, help='Tile size, 0 for no tile during testing')
    parser.add_argument('--tile_pad', type=int, default=10, help='Tile padding')
    parser.add_argument('--pre_pad', type=int, default=0, help='Pre padding size at each border')
    parser.add_argument('--alpha_upsampler',type=str,default='realesrgan',help='The upsampler for the alpha channels. Options: realesrgan | bicubic')
    parser.add_argument('--ext',type=str,default='auto',help='Image extension. Options: auto | jpg | png, auto means using the same extension as inputs')
    parser.add_argument('--output_dir',type=str,default='yuv_result')
    parser.add_argument('--network',type=str,default='RDN_483')
    args = parser.parse_args([])

    for video in os.listdir(args.input_dir):
        args.input_dir_single = os.path.join(args.input_dir,video)
        if  args.input_dir_single [-4:]=='.mp4':
            main(args)

    # for video_folder in os.listdir(args.input_dir):
    #     video_path=os.path.join(args.input_dir,video_folder)
    #     for video_name in os.listdir(video_path):
    #         args.input_dir_single = os.path.join(video_path,video_name)
    #         if  args.input_dir_single [-4:]=='.mp4':
    #             main(args)



# CUDA_VISIBLE_DEVICES=3 python inference_realesrgan_y2.py --network RDN_483 --model_path /mnt/vdb/jiahui/gitlab/VideoRestoration/weights/for_live/tblive1.0_500.pth --input /mnt/vdb/jiahui/gitlab/utils/1079057664_459303830721_37daca443d328bd4563cdfaaad233960_1_8_windows.mp4 --scale 1 --output_dir /mnt/vdb/jiahui/gitlab/utils/