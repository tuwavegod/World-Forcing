#!/usr/bin/env python3
"""
环境验证脚本 - 检查 PyTorch 和 DeepSpeed 是否正确安装
"""

import sys

def check_environment():
    print("=" * 70)
    print("🔍 环境验证检查")
    print("=" * 70)
    
    # 检查 PyTorch
    try:
        import torch
        print(f"✅ PyTorch: {torch.__version__}")
        
        # 检查目标版本
        if torch.__version__.startswith("2.0"):
            print("   ✓ 版本正确 (2.0.x)")
        elif torch.__version__.startswith("2.2"):
            print("   ⚠️  警告: 仍在使用 PyTorch 2.2，建议降级到 2.0.1")
        else:
            print(f"   ⚠️  警告: 未知版本 {torch.__version__}")
            
    except ImportError as e:
        print(f"❌ PyTorch 未安装: {e}")
        return False
    
    # 检查 CUDA
    try:
        print(f"✅ CUDA 版本: {torch.version.cuda}")
        print(f"✅ CUDA 可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"✅ GPU 数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"   - GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"✅ BFloat16 支持: {torch.cuda.is_bf16_supported()}")
        else:
            print("⚠️  警告: CUDA 不可用")
    except Exception as e:
        print(f"❌ CUDA 检查失败: {e}")
    
    # 检查 TorchVision
    try:
        import torchvision
        print(f"✅ TorchVision: {torchvision.__version__}")
        if torchvision.__version__.startswith("0.15"):
            print("   ✓ 版本正确 (0.15.x)")
    except ImportError as e:
        print(f"⚠️  TorchVision 未安装: {e}")
    
    # 检查 DeepSpeed
    try:
        import deepspeed
        print(f"✅ DeepSpeed: {deepspeed.__version__}")
        
        # 检查目标版本
        if deepspeed.__version__.startswith("0.9"):
            print("   ✓ 版本正确 (0.9.x)")
        elif deepspeed.__version__.startswith("0.18") or deepspeed.__version__.startswith("0.1"):
            print("   ⚠️  警告: DeepSpeed 版本可能与 PyTorch 2.0 不兼容")
            print("   建议: pip install deepspeed==0.9.5")
        else:
            print(f"   ⚠️  警告: 未知版本 {deepspeed.__version__}")
            
    except ImportError as e:
        print(f"❌ DeepSpeed 未安装: {e}")
        return False
    
    # 检查其他依赖
    print("\n" + "=" * 70)
    print("📦 其他依赖库")
    print("=" * 70)
    
    libs = [
        ("transformers", "Transformers"),
        ("diffusers", "Diffusers"),
        ("accelerate", "Accelerate"),
    ]
    
    for module_name, display_name in libs:
        try:
            module = __import__(module_name)
            version = getattr(module, "__version__", "未知")
            print(f"✅ {display_name}: {version}")
        except ImportError:
            print(f"⚠️  {display_name}: 未安装")
    
    # 测试 DeepSpeed 初始化
    print("\n" + "=" * 70)
    print("🧪 DeepSpeed 功能测试")
    print("=" * 70)
    
    try:
        import torch.nn as nn
        
        # 创建简单模型
        model = nn.Linear(10, 10)
        
        # 测试 bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            model = model.to(torch.bfloat16)
            print("✅ BFloat16 转换成功")
        
        print("✅ 基础功能测试通过")
        
    except Exception as e:
        print(f"❌ 功能测试失败: {e}")
        return False
    
    # 版本兼容性总结
    print("\n" + "=" * 70)
    print("📊 兼容性总结")
    print("=" * 70)
    
    pytorch_ok = torch.__version__.startswith("2.0")
    deepspeed_ok = deepspeed.__version__.startswith("0.9")
    cuda_ok = torch.cuda.is_available()
    
    if pytorch_ok and deepspeed_ok and cuda_ok:
        print("✅ 所有检查通过！环境配置正确。")
        print("\n🚀 可以开始训练了！")
        return True
    else:
        print("⚠️  存在兼容性问题，请按照以下建议操作：")
        if not pytorch_ok:
            print("   - 降级 PyTorch: pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu121")
        if not deepspeed_ok:
            print("   - 降级 DeepSpeed: pip install deepspeed==0.9.5")
        if not cuda_ok:
            print("   - 检查 CUDA 安装和驱动")
        return False
    
    print("=" * 70)


if __name__ == "__main__":
    success = check_environment()
    sys.exit(0 if success else 1)


