import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt

assert trt.__version__ == '8.6.1'
TRT_LOGGER = trt.Logger(trt.Logger.ERROR)


def load_engine(path):
    with open(path, 'rb') as f, trt.Runtime(TRT_LOGGER) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    return engine


def get_input_tensor_names(engine: trt.ICudaEngine) -> list[str]:
    input_tensor_names = []
    for binding in engine:
        if engine.get_tensor_mode(binding) == trt.TensorIOMode.INPUT:
            input_tensor_names.append(binding)
    return input_tensor_names


def get_output_tensor_names(engine: trt.ICudaEngine) -> list[str]:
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
        # self.context.active_optimization_profile = 0#增加部分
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

    def __call__(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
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
            # print(arr.shape)   #  (1, 3, 1, 1920, 1088)
            self.context.set_input_shape(name, arr.shape)
            # self.context.set_tensor_shape(name, arr.shape)

        buffers_host = []
        buffers_device = []
        # copy input data to device
        for name, arr in zip(self.input_tensor_names, inputs):
            host = cuda.pagelocked_empty(arr.shape, dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
            device = cuda.mem_alloc(arr.nbytes)
            print("input",arr.shape)     # cuda 0
            # print(host)    # cpu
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
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        # self.context.set_optimization_profile_async(0, self.stream.handle)
        # Record the end event
        self.end_event.record(self.stream)

        # self.memory.copy_to_host()

        output_buffers = {}
        for name in self.output_tensor_names:
            print("output", self.output_allocator.shapes[name])
            # arr = cuda.pagelocked_empty(self.output_allocator.shapes[name], dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
            arr = cuda.pagelocked_empty([1,3,1,1920,1088], dtype=trt.nptype(self.engine.get_tensor_dtype(name)))

            cuda.memcpy_dtoh_async(arr, self.output_allocator.buffers[name], stream=self.stream)
            output_buffers[name] = arr

        # Synchronize the stream
        self.stream.synchronize()

        return output_buffers
    
def check_image_size(x):
        _, _, h, w = x.size()
        mod_pad_h = (4 - h % 4) % 4
        mod_pad_w = (4 - w % 4) % 4
        x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode='reflect')
        return x, h, w

if __name__ == '__main__':

    engine_path = '/mnt/nfs0/tianlang/tianlang/duanshipin_copy/shixu_1920_1088_T4.trtmodel'
     # Load TRT engine
    logger = trt.Logger(trt.Logger.ERROR)
    trt.init_libnvinfer_plugins(logger, namespace="")
    processor = InferTRT(engine_path)

    img = np.random.randint(0, 255, (1, 3, 1, 1920, 1088))
    
    height, width = img.shape[-2:]
    if height % 4 != 0:
        pad_height = 4 - (height % 4)
    else:
        pad_height = 0
    if width % 4 != 0:
        pad_width = 4 - (width % 4)
    else:
        pad_width = 0
        
    img = np.pad(img, ((0, 0), (0, 0), (0, 0), (0, pad_height), (0, pad_width)), mode='constant')
    
    img = np.float32(img / 255.)

    alpha = np.ones((1,1), dtype='float32')

    inputs = { 'input': img}
    outputs = processor(inputs).get('output')
    print(outputs.shape)
    print(img.mean(), outputs.mean())
    print(type(outputs))
    # np.savetxt("results_onnx.txt", np.array(outputs).flatten(), fmt='%f', delimiter=' ' , newline='\n', header='', footer='', comments='')
