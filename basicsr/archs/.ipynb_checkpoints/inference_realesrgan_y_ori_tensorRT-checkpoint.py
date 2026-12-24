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


from torch.nn import functional as F
from collections import OrderedDict 
import sys
# from rdn483_arch  import *
# from basicsr.archs.unet_arch import UNetVEAlqv13_w2d_np
from path import Path
sys.path.append('basicsr') 

# from basicsr.archs.basicvsrpp_arch import BasicVSRPlusPlus

from basicsr.archs.basicvsrpp_arch_padding import BasicVSRPlusPlus


import tensorrt as trt
from cuda import cudart
import common


class TensorRTInfer:
    """
    Implements inference for the BasicVSRPlusPlus engine.
    """

    def __init__(self, engine_path):
        """
        :param engine_path: The path to the serialized engine to load from disk.
        """
        # Load TRT engine
        self.logger = trt.Logger(trt.Logger.ERROR)
        trt.init_libnvinfer_plugins(self.logger, namespace="")
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            assert runtime
            self.engine = runtime.deserialize_cuda_engine(f.read())
        assert self.engine
        self.context = self.engine.create_execution_context()
        assert self.context

        # Setup I/O bindings
        self.inputs = []
        self.outputs = []
        self.allocations = []
        for i in range(self.engine.num_bindings):
            is_input = False
            if self.engine.binding_is_input(i):
                is_input = True
            name = self.engine.get_binding_name(i)
            dtype = np.dtype(trt.nptype(self.engine.get_binding_dtype(i)))
            shape = self.context.get_binding_shape(i)
            if is_input and shape[0] < 0:
                assert self.engine.num_optimization_profiles > 0
                profile_shape = self.engine.get_profile_shape(0, name)
                assert len(profile_shape) == 3  # min,opt,max
                # Set the *max* profile as binding shape
                self.context.set_binding_shape(i, profile_shape[2])
                shape = self.context.get_binding_shape(i)
            if is_input:
                self.batch_size = shape[0]
            size = dtype.itemsize
            for s in shape:
                size *= s
            allocation = common.cuda_call(cudart.cudaMalloc(size))
            host_allocation = None if is_input else np.zeros(shape, dtype)
            binding = {
                "index": i,
                "name": name,
                "dtype": dtype,
                "shape": list(shape),
                "allocation": allocation,
                "host_allocation": host_allocation,
            }
            self.allocations.append(allocation)
            if self.engine.binding_is_input(i):
                self.inputs.append(binding)
            else:
                self.outputs.append(binding)
            # print("{} '{}' with shape {} and dtype {}".format(
            #     "Input" if is_input else "Output",
            #     binding['name'], binding['shape'], binding['dtype']))

        assert self.batch_size > 0
        assert len(self.inputs) > 0
        assert len(self.outputs) > 0
        assert len(self.allocations) > 0

    def input_spec(self):
        """
        Get the specs for the input tensor of the network. Useful to prepare memory allocations.
        :return: Two items, the shape of the input tensor and its (numpy) datatype.
        """
        return self.inputs[0]['shape'], self.inputs[0]['dtype']

    def output_spec(self):
        """
        Get the specs for the output tensors of the network. Useful to prepare memory allocations.
        :return: A list with two items per element, the shape and (numpy) datatype of each output tensor.
        """
        specs = []
        for o in self.outputs:
            specs.append((o['shape'], o['dtype']))
        return specs

    def infer(self, batch):
        """
        Execute inference on a batch of images.
        :param batch: A numpy array holding the image batch.
        :return A list of outputs as numpy arrays.
        """
        # Copy I/O and Execute
        common.memcpy_host_to_device(self.inputs[0]['allocation'], batch)
        self.context.execute_v2(self.allocations)
        for o in range(len(self.outputs)):
            common.memcpy_device_to_host(self.outputs[o]['host_allocation'], self.outputs[o]['allocation'])
        return [o['host_allocation'] for o in self.outputs]

    def process(self, input):
        """
        Execute inference on a batch of images. The images should already be batched and preprocessed, as prepared by
        the ImageBatcher class. Memory copying to and from the GPU device will be performed here.
        :param batch: A numpy array holding the image batch.
        :param scales: The image resize scales for each image in this batch. Default: No scale postprocessing applied.
        :return: A nested list for each image in the batch and each detection in the list.
        """
        # Run inference
        outputs = self.infer(input)

        # Process the results
        # nums = outputs[0]
        # boxes = outputs[1]
        # scores = outputs[2]
        # classes = outputs[3]
        # detections = []
        # normalized = (np.max(boxes) < 2.0)
        # for i in range(self.batch_size):
        #     detections.append([])
        #     for n in range(int(nums[i])):
        #         scale = self.inputs[0]['shape'][2] if normalized else 1.0
        #         if scales and i < len(scales):
        #             scale /= scales[i]
        #         if nms_threshold and scores[i][n] < nms_threshold:
        #             continue
        #         detections[i].append(
        #             {
        #                 "ymin": boxes[i][n][0] * scale,
        #                 "xmin": boxes[i][n][1] * scale,
        #                 "ymax": boxes[i][n][2] * scale,
        #                 "xmax": boxes[i][n][3] * scale,
        #                 "score": scores[i][n],
        #                 "class": int(classes[i][n]),
        #             }
        #         )
        return outputs



def main(args):


    # gt_file_list = os.listdir(args.input_dir) #sorted(glob.glob(os.path.join(args.input_dir, '*.{}'.format('mp4'))))
    
    
    
    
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
    
    cmd = '/opt/transfix/ffmpeg-5.1.2.20240815/bin/ffmpeg -i {} -vsync 0 -pix_fmt yuv420p  -y {}'.format(video_path, in_yuv)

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

    num_frames = 5 #deal 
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

        
        frames = frames.reshape(-1, 1,height, width)  # (-1, 1,height, width) 适应多帧形状
        

        # pad_height = (4 - frames.shape[2] % 4) % 4
        # pad_width = (4 - frames.shape[3] % 4) % 4
        # if pad_height > 0 or pad_width > 0:
        #     frames = np.pad(frames, ((0, 0), (0, 0), (0, pad_height), (0, pad_width)), mode='constant')
        
        frames = frames / 255.0  # 归一化
  
        upsampler.pre_process(frames)
        if args.tile:
            upsampler.tile_process()
        else:
            upsampler.process()

        output_img = upsampler.post_process()

        output_img = np.array(output_img)

        output_img = torch.tensor(output_img)
        output_img = output_img.data.float().cpu().clamp_(0, 1).numpy()
       
        output_img = np.squeeze(output_img)
      
        if pad_height > 0 or pad_width > 0:
            if len(output_img.shape)==3:
                output_img = output_img[:, :height, :width]  # 使用原始尺寸去掉 padding
            if len(output_img.shape)==2:
                output_img = output_img[:height, :width]

            
        
        
        Yd = (output_img * 255.0).round().astype(np.uint8)
     
        if len(Yd.shape)==3:
            for i in range(Yd.shape[0]):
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
    
    # params = "-c:v libx264 -pix_fmt yuv420p -preset medium"
    # out_mp4 = out_yuv.replace(".yuv","_qp_0.mp4")
    # command = '/usr/local/bin/ffmpeg -s {}x{} -r {} -vsync 0 -i {} {} -qp 0 {} -y'.format(width, height, fps, out_yuv, params, out_mp4)
    # os.system(command)
    # print(command)


    out_mp4 = out_yuv.replace(".yuv",".mp4")
    command = '/opt/transfix/ffmpeg-4.2.2.20220831/bin/ffmpeg -s {}x{} -r:v {} -i {}  -bufsize:v 6000000 -codec:v libs265 -color_primaries:v bt709 -color_range:v tv -color_trc:v bt709 -colorspace:v bt709 -crf:v 24 -enc_time_base:v 1/15360 -g:v 250 -maxrate:v 4000000 -pix_fmt:v yuv420p -preset:v veryslow -r:v {} -s265-params:v pools=4:limit-refs=0:b-adapt=3:bframes=15:psnr=1:ssim=1:cbqpoffs=-1:crqpoffs=-1:aq-mode=1:aq-strength=1.1:tune-ssim=1:dynamic-crf=1:dcrf-usecrf=1:roi=1.25:roi-det-size=320:roi-det-freq=3:roi-model-path=/opt/transfix/s265-2.0.1/lib64/faceROI-model.mnn:jnd=0.7:info=0 -tag:v hvc1 -threads:v 3 -tune:v ssim -vsync:v passthrough -movflags +faststart -map_metadata -1 -bitexact -f mp4 {}'.format(width, height, fps, out_yuv, fps, out_mp4)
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
        if network == 'RDN_483':
            # model = RDN(channel=1,growth_rate=48,rdb_number=3)
            # model = RDN(1,48,3)
            # model = RDN_ps2(channel=1,growth_rate=48,rdb_number=3)
            # state_dict = torch.load("model/zhimei_pro_video_enhance_model.pth").get('params_ema')
            # model = UNetVEAlqv13_w2d_np(num_in_ch=1, ngf=8) 
            model = BasicVSRPlusPlus(mid_channels=32, num_blocks=16)
            # model = BasicVSRPlusPlus(mid_channels=128, num_blocks=25)
            # model.load_state_dict(torch.load(args.model_path)['params'], strict=True)
        loadnet = torch.load(model_path)
        if 'params_ema' in loadnet:
            keyname = 'params_ema'
        else:
            keyname = 'params'
        model.load_state_dict(loadnet[keyname], strict=True)   
        # model.load_state_dict(loadnet, strict=True)

        model.eval()
        self.model = model.to(self.device)

    def pre_process(self, img):
        # img = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
        img = torch.from_numpy(img).float()
        self.img = img.unsqueeze(0).to(self.device)

        # # pre_pad
        # if self.pre_pad != 0:
        #     self.img = F.pad(self.img, (0, self.pre_pad, 0, self.pre_pad), 'reflect')
        # # mod pad
        # if self.scale == 2:
        #     self.mod_scale = 2
        # elif self.scale == 1:
        #     self.mod_scale = 4
        # if self.mod_scale is not None:
        #     self.mod_pad_h, self.mod_pad_w = 0, 0
        #     _, _, h, w = self.img.size()
        #     if (h % self.mod_scale != 0):
        #         self.mod_pad_h = (self.mod_scale - h % self.mod_scale)
        #     if (w % self.mod_scale != 0):
        #         self.mod_pad_w = (self.mod_scale - w % self.mod_scale)
        #     self.img = F.pad(self.img, (0, self.mod_pad_w, 0, self.mod_pad_h), 'reflect')

    def process(self):
        #try:
            # inference
        # with torch.no_grad():
            # print('################in',self.img.shape)
            # self.output = self.model(self.img)
            # print('################out',self.output.shape)
        #except Exception as error:
        #    print('Error', error)
        trt_infer = TensorRTInfer("/mnt/nfs0/wuchengbin/xuqian/BasicVSRPlusPlus_rt_1031_960x720.trtmodel")
        self.output = trt_infer.infer(self.img.cpu().numpy())


    def tile_process(self):
        """Modified from: https://github.com/ata4/esrgan-launcher
        """
        batch, channel, height, width = self.img.shape
        output_height = height * self.scale
        output_width = width * self.scale
        output_shape = (batch, channel, output_height, output_width)

        # start with black image
        self.output = self.img.new_zeros(output_shape)
        tiles_x = math.ceil(width / self.tile_size)
        tiles_y = math.ceil(height / self.tile_size)

        # loop over all tiles
        for y in range(tiles_y):
            for x in range(tiles_x):
                # extract tile from input image
                ofs_x = x * self.tile_size
                ofs_y = y * self.tile_size
                # input tile area on total image
                input_start_x = ofs_x
                input_end_x = min(ofs_x + self.tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + self.tile_size, height)

                # input tile area on total image with padding
                input_start_x_pad = max(input_start_x - self.tile_pad, 0)
                input_end_x_pad = min(input_end_x + self.tile_pad, width)
                input_start_y_pad = max(input_start_y - self.tile_pad, 0)
                input_end_y_pad = min(input_end_y + self.tile_pad, height)

                # input tile dimensions
                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y
                tile_idx = y * tiles_x + x + 1
                input_tile = self.img[:, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad]

                # upscale tile
                try:
                    with torch.no_grad():
                        output_tile = self.model(input_tile)
                except Exception as error:
                    print('Error', error)
                print('\tTile {}/{}'.format(tile_idx,tiles_x * tiles_y))

                # output tile area on total image
                output_start_x = input_start_x * self.scale
                output_end_x = input_end_x * self.scale
                output_start_y = input_start_y * self.scale
                output_end_y = input_end_y * self.scale

                # output tile area without padding
                output_start_x_tile = (input_start_x - input_start_x_pad) * self.scale
                output_end_x_tile = output_start_x_tile + input_tile_width * self.scale
                output_start_y_tile = (input_start_y - input_start_y_pad) * self.scale
                output_end_y_tile = output_start_y_tile + input_tile_height * self.scale

                # put tile into output image
                self.output[:, :, output_start_y:output_end_y,
                            output_start_x:output_end_x] = output_tile[:, :, output_start_y_tile:output_end_y_tile,
                                                                       output_start_x_tile:output_end_x_tile]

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
    parser.add_argument('--input_dir', type=str, default='/mnt/nfs0/wuchengbin/xuqian/yuv_result/', help='Input image or folder')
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
    parser.add_argument('--output_dir',type=str,default='/mnt/nfs0/wuchengbin/xuqian/yuv_result0/')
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