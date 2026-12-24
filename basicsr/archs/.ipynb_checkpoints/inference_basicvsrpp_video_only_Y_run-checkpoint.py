import argparse
import cv2
import glob
import os
import shutil
import torch
from os import path as osp
from basicvsrpp_arch import BasicVSRPlusPlus
# from basicsr.data.data_util import read_img_seq
# from img_util import tensor2img,img2tensor

import numpy as np


# from basicsr.archs.basicvsrpp_arch import BasicVSRPlusPlus
# from basicsr.data.data_util import read_img_seq
# from basicsr.utils.img_util import tensor2img



def img2tensor_yuv(imgs, pad, bgr2rgb=False, float32=True):
    """Numpy array to tensor.

    Args:
        imgs (list[ndarray] | ndarray): Input images.
        bgr2rgb (bool): Whether to change bgr to rgb.
        float32 (bool): Whether to change to float32.

    Returns:
        list[tensor] | tensor: Tensor images. If returned results only have
            one element, just return tensor.
    """

    def _totensor(img,pad, bgr2rgb, float32):
        
        
        img=np.expand_dims(img,2)
        img = torch.from_numpy(img.transpose(2, 0, 1))
   
        img = torch.nn.functional.pad(img.unsqueeze(0), pad, "constant", 0).squeeze(0)

        if float32:
            img = img.float()
        return img

    if isinstance(imgs, list):
        # print("len(imgs)",len(imgs))
       
        return [_totensor(img,pad, bgr2rgb, float32) for img in imgs]
       
    else:
        return _totensor(imgs,pad, bgr2rgb, float32)

def tensor2img_yuv(tensor, rgb2bgr=False, out_type=np.uint8, min_max=(0, 1)):
    """Convert torch Tensors into image numpy arrays.

    After clamping to [min, max], values will be normalized to [0, 1].

    Args:
        tensor (Tensor or list[Tensor]): Accept shapes:
            1) 4D mini-batch Tensor of shape (B x 3/1 x H x W);
            2) 3D Tensor of shape (3/1 x H x W);
            3) 2D Tensor of shape (H x W).
            Tensor channel should be in RGB order.
        rgb2bgr (bool): Whether to change rgb to bgr.
        out_type (numpy type): output types. If ``np.uint8``, transform outputs
            to uint8 type with range [0, 255]; otherwise, float type with
            range [0, 1]. Default: ``np.uint8``.
        min_max (tuple[int]): min and max values for clamp.

    Returns:
        (Tensor or list): 3D ndarray of shape (H x W x C) OR 2D ndarray of
        shape (H x W). The channel order is BGR.
    """
    if not (torch.is_tensor(tensor) or (isinstance(tensor, list) and all(torch.is_tensor(t) for t in tensor))):
        raise TypeError(f'tensor or list of tensors expected, got {type(tensor)}')

    if torch.is_tensor(tensor):
        tensor = [tensor]
    result = []
    for _tensor in tensor:
        _tensor = _tensor.squeeze(0).float().detach().cpu().clamp_(*min_max)
        _tensor = (_tensor - min_max[0]) / (min_max[1] - min_max[0])

        n_dim = _tensor.dim()
        if n_dim == 4:
            print("4DDDDD")
            img_np = make_grid(_tensor, nrow=int(math.sqrt(_tensor.size(0))), normalize=False).numpy()
            img_np = img_np.transpose(1, 2, 0)
            if rgb2bgr:
                img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif n_dim == 3:
            print("3DDDDD")
            img_np = _tensor.numpy()
            img_np = img_np.transpose(1, 2, 0)
            if img_np.shape[2] == 1:  # gray image
                img_np = np.squeeze(img_np, axis=2)
            else:
                if rgb2bgr:
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif n_dim == 2:
            print("2DDDDD")
            img_np = _tensor.numpy()
        else:
            raise TypeError(f'Only support 4D, 3D or 2D tensor. But received with dimension: {n_dim}')
            # print("last frame")
        if out_type == np.uint8:
            # Unlike MATLAB, numpy.unit8() WILL NOT round by default.
            img_np = (img_np * 255.0).round()
        img_np = img_np.astype(out_type)
        result.append(img_np)
    if len(result) == 1:
        result = result[0]
    return result




def read_img_seq_yuv(path, require_mod_crop=False, scale=1, return_imgname=False):
    """Read a sequence of images from a given folder path.

    Args:
        path (list[str] | str): List of image paths or image folder path.
        require_mod_crop (bool): Require mod crop for each image.
            Default: False.
        scale (int): Scale factor for mod_crop. Default: 1.
        return_imgname(bool): Whether return image names. Default False.

    Returns:
        Tensor: size (t, c, h, w), RGB, [0, 1].
        list[str]: Returned image name list.
    """
    if isinstance(path, list):
        img_paths = path
    else:
        img_paths = sorted(list(scandir(path, full_path=True)))
    # imgs = [cv2.imread(v).astype(np.float32) / 255. for v in img_paths]
    img_ys=[]
    # img_us=[]
    # img_vs=[]
    img_yuvs=[]
    img_pads=[]
    for v in img_paths:
        img=cv2.imread(v,cv2.IMREAD_UNCHANGED)
        height, width = img.shape[0:2]
  
        img_yuv=cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420) 
      
        pad = (0,0, (4 - height % 4) % 4,  (4 - width % 4) % 4)
   
        Y = img_yuv[0:height, 0:width]  # Y 通道
        U = img_yuv[height:height + (height // 2), 0:(width // 2)]  # U 通道
        V = img_yuv[height + (height // 2):height + (height // 2) + (height // 2), 0:(width // 2)]  # V 通道
        Y=Y.astype(np.float32) / 255.
        img_yuvs.append(img_yuv)
        img_ys.append(Y)
        img_pads.append(pad)
        # img_us.append(U)
        # img_vs.append(V)
        


    img_ys = img2tensor_yuv(img_ys,pad,bgr2rgb=False, float32=True)
    img_ys = torch.stack(img_ys, dim=0)

    if return_imgname:
        imgnames = [osp.splitext(osp.basename(path))[0] for path in img_paths]
        return img_ys,img_yuvs,imgnames,img_pads
    else:
        return img_ys,img_yuvs,img_pads


def inference(img_ys,img_yuvs,img_pads,imgnames, model, save_path):
    with torch.no_grad():
        print('aaaa',img_ys.shape)
        outputs = model(img_ys)
        print('bbb', outputs.shape)

    # save imgs
   
    outputs = outputs.squeeze()
    if len(outputs.size())==2:
        outputs=outputs.unsqueeze(0)
   
    outputs = list(outputs)
   
    for idx, (output, imgname) in enumerate(zip(outputs, imgnames)):
        
        output_Y = tensor2img_yuv(output.unsqueeze(0))
       
        height, width = output.shape

        # enhanced_img_yuv = np.empty((height + height // 2, width))
        # enhanced_img_yuv[0:height, 0:width] = output_Y  # Replace Y channel
        # enhanced_img_yuv[height:height + (height // 2), 0:(width // 2)] = img_us[idx]  # U channel
        # enhanced_img_yuv[height + (height // 2):, 0:(width // 2)] = img_vs[idx]  # V channel
     
        enhanced_img_yuv = img_yuvs[idx]
        
        enhanced_img_yuv[0:(height-img_pads[idx][2]), 0:(width-img_pads[idx][3])] = output_Y[0:(height-img_pads[idx][2]), 0:(width-img_pads[idx][3])]

        rgb_frame = cv2.cvtColor(enhanced_img_yuv, cv2.COLOR_YUV2BGR_I420)

        cv2.imwrite(os.path.join(save_path, f'{imgname}_BasicVSRPP.png'), rgb_frame)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='/mnt/vdb/ziqian/code/sharp_enhance/BasicSR/BasicSR-master/basicsr/archs/model_test/red_deblur_kernel_perceptual.pth')
    # parser.add_argument('--input_path', type=str, default='/mnt/nfs0/ziqian/temporl_data/test/top_200_clip/473366785510_25fps.mp4', help='input test image folder')
    parser.add_argument('--input_path_all', type=str, default='/mnt/nfs1/ziqian/temporal_data/deblur_src/', help='save image path')
    parser.add_argument('--save_path_all', type=str, default='/mnt/nfs1/ziqian/temporal_data/detail_jpeg_red_ori_deblur_perceptual', help='save image path')
    parser.add_argument('--interval', type=int, default=20, help='interval size')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # set up model
    model = BasicVSRPlusPlus(mid_channels=32, num_blocks=16)
    model.load_state_dict(torch.load(args.model_path)['params'], strict=True)
    model.eval()
    model = model.to(device)

    os.makedirs(args.save_path_all, exist_ok=True)

    # extract images from video format files
   


    for video_path in os.listdir(args.input_path_all):
        args.input_path= os.path.join(args.input_path_all,video_path)
        input_path = args.input_path
        use_ffmpeg = False
        if not os.path.isdir(input_path):
            use_ffmpeg = True
            video_name = os.path.splitext(os.path.split(args.input_path)[-1])[0]
            input_path = os.path.join(args.save_path_all,'tmp1', video_name)
            args.save_path=os.path.join(args.save_path_all, video_name)
            os.makedirs(args.save_path, exist_ok=True)
            os.makedirs(input_path, exist_ok=True)
            os.system(f'/usr/local/bin/ffmpeg -vsync 0 -i {args.input_path} {input_path}/frame%08d.png')
        imgs_list = sorted(glob.glob(os.path.join(input_path, '*')))
        
        num_imgs = len(imgs_list)
        print("len(imgs_list)",len(imgs_list))
        if len(imgs_list) <= args.interval:  # too many images may cause CUDA out of memory
            img_ys,img_yuvs,imgnames,img_pads = read_img_seq_yuv(imgs_list, return_imgname=True)
            img_ys = img_ys.unsqueeze(0).to(device)
            inference(img_ys, img_yuvs,img_pads,imgnames, model, args.save_path)
        else:
            for idx in range(0, num_imgs, args.interval):
                interval = min(args.interval, num_imgs - idx)
                img_ys,img_yuvs,imgnames,img_pads = read_img_seq_yuv(imgs_list[idx:idx + interval], return_imgname=True)
                img_ys = img_ys.unsqueeze(0).to(device)
                inference(img_ys,img_yuvs,img_pads,imgnames, model, args.save_path)
        
        shutil.rmtree(input_path)










    
    



    


    # delete ffmpeg output images
    # if use_ffmpeg:
    #    


if __name__ == '__main__':
    main()
