import tensorrt as trt

def build_engine_with_profiles(onnx_file_path, trt_file_path, max_batch_size=1):
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    #初始化注册插件层
    trt.init_libnvinfer_plugins(TRT_LOGGER, '')
    

    # 创建构建器
    builder = trt.Builder(TRT_LOGGER)
    # builder.max_batch_size = max_batch_size

    # 创建网络对象
    network = builder.create_network(flags=0)

    # 创建ONNX解析器
    parser = trt.OnnxParser(network, TRT_LOGGER)

    # 读取ONNX模型
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print("Failed to parse the ONNX model:")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None

    # 创建优化配置
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30) # 1 MiB trt 10
    # config.set_max_workspace_size(1 << 30)  # 1 GiB trt 8  
    config.set_flag(trt.BuilderFlag.FP16)    # 启用 FP16（确保你的硬件支持）

    # 创建优化配置文件
    profile1 = builder.create_optimization_profile()
    profile1.set_shape("input1", (1, 1, 200, 200), (1, 1, 1080, 1920), (1, 1, 1080, 1920))# 横屏
    profile1.set_shape("input2", (1, 1, 200, 200), (1, 1, 1080, 1920), (1, 1, 1080, 1920))  # 横屏
    profile1.set_shape("input3", (1, 1, 200, 200), (1, 1, 1080, 1920), (1, 1, 1080, 1920))  # 横屏
    profile1.set_shape("input4", (1, 1, 200, 200), (1, 1, 1080, 1920), (1, 1, 1080, 1920))  # 横屏
    profile1.set_shape("input5", (1, 1, 200, 200), (1, 1, 1080, 1920), (1, 1, 1080, 1920))  # 横屏
    profile1.set_shape("alpha", (1,1),(1,1),(1,1))  # 横屏
    profile2 = builder.create_optimization_profile()
    profile2.set_shape("input1", (1, 1, 200, 200), (1, 1, 1920, 1080), (1, 1, 1920, 1080))  # 竖屏
    profile2.set_shape("input2", (1, 1, 200, 200), (1, 1, 1920, 1080), (1, 1, 1920, 1080))  # 竖屏
    profile2.set_shape("input3", (1, 1, 200, 200), (1, 1, 1920, 1080), (1, 1, 1920, 1080))  # 竖屏
    profile2.set_shape("input4", (1, 1, 200, 200), (1, 1, 1920, 1080), (1, 1, 1920, 1080))  # 竖屏
    profile2.set_shape("input5", (1, 1, 200, 200), (1, 1, 1920, 1080), (1, 1, 1920, 1080))  # 竖屏
    profile2.set_shape("alpha", (1,1),(1,1),(1,1))  # 横屏

    # 合并多个优化配置文件
    config.add_optimization_profile(profile1)
    config.add_optimization_profile(profile2)

    # 构建 TensorRT 引擎
    engine = builder.build_serialized_network(network, config)# trt10
    # engine = builder.build_serialized_network(network, config)# trt8

    if engine is None:
        print("Failed to create the TensorRT engine.")
        return None

    # 序列化并保存引擎
    with open(trt_file_path, 'wb') as f:
        f.write(engine.serialize()) #8   
        f.write(engine) #10  

    print(f"Model converted to TensorRT and saved to {trt_file_path}.")
    return engine

# 示例用法
onnx_file_path = '/mnt/nfs2/tianlang/duanshipin_copy/onnx/BasicVSR_dymatic_padding_1920x1088_each_fp16-uint8-normalize_weight.onnx'  # 输入的 ONNX 模型路径
trt_file_path = 'model.trt'      # 输出的 TensorRT 模型路径
max_batch_size = 1

# 将 ONNX 模型转换为 TensorRT 引擎
engine = build_engine_with_profiles(onnx_file_path, trt_file_path, max_batch_size)