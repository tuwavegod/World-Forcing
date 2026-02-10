#!/usr/bin/env python3
"""
方案C：简化的JAX到PyTorch权重转换
只转换OpenPI的关键权重，跳过复杂的Orbax API
"""

import os
import pathlib
import numpy as np
import torch
import orbax.checkpoint as ocp
import jax
from flax import traverse_util
import safetensors.torch

def load_jax_checkpoint_simple(checkpoint_dir):
    """
    使用简化的方法加载JAX checkpoint
    """
    checkpoint_dir = pathlib.Path(checkpoint_dir)
    params_path = checkpoint_dir / "params"
    
    print(f"📂 加载 JAX checkpoint: {params_path}")
    
    # 使用Orbax直接restore，不依赖metadata结构
    with ocp.PyTreeCheckpointer() as ckptr:
        # 直接restore整个checkpoint
        restored = ckptr.restore(params_path)
        print(f"✓ Checkpoint 加载成功")
        print(f"  类型: {type(restored)}")
        
        # 打印顶层keys
        if isinstance(restored, dict):
            print(f"  顶层keys: {list(restored.keys())}")
        
        return restored

def flatten_jax_params(params):
    """
    将JAX参数树展平为字典
    """
    flat_params = traverse_util.flatten_dict(params, sep='/')
    
    # 移除 'value' 后缀（如果存在）
    cleaned_params = {}
    for key, value in flat_params.items():
        if isinstance(key, tuple):
            key_str = '/'.join(key)
        else:
            key_str = str(key)
        
        # 移除 /value 后缀
        if key_str.endswith('/value'):
            key_str = key_str[:-6]
        
        cleaned_params[key_str] = value
    
    return cleaned_params

def convert_jax_to_pytorch_tensor(jax_array):
    """
    将JAX/NumPy数组转换为PyTorch tensor
    """
    if isinstance(jax_array, jax.Array):
        np_array = np.array(jax_array)
    else:
        np_array = jax_array
    
    return torch.from_numpy(np_array)

def main():
    # 配置
    jax_checkpoint = "/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero"
    output_path = "/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero_pytorch"
    
    print("=" * 60)
    print("🔄 简化的 JAX → PyTorch 权重转换")
    print("=" * 60)
    print(f"📥 输入: {jax_checkpoint}")
    print(f"📤 输出: {output_path}")
    print()
    
    # 1. 加载JAX checkpoint
    try:
        jax_params = load_jax_checkpoint_simple(jax_checkpoint)
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print()
    
    # 2. 展平参数
    print("📊 展平参数树...")
    flat_params = flatten_jax_params(jax_params)
    print(f"✓ 找到 {len(flat_params)} 个参数")
    
    # 打印前10个参数名
    print("\n前10个参数:")
    for i, key in enumerate(list(flat_params.keys())[:10]):
        shape = flat_params[key].shape if hasattr(flat_params[key], 'shape') else 'N/A'
        print(f"  {i+1}. {key}: {shape}")
    
    print()
    
    # 3. 转换为PyTorch格式
    print("🔄 转换为 PyTorch tensors...")
    pytorch_state_dict = {}
    
    for key, value in flat_params.items():
        try:
            pytorch_state_dict[key] = convert_jax_to_pytorch_tensor(value)
        except Exception as e:
            print(f"⚠️  跳过 {key}: {e}")
    
    print(f"✓ 成功转换 {len(pytorch_state_dict)} 个参数")
    
    # 4. 保存为safetensors格式
    print()
    print("💾 保存 PyTorch checkpoint...")
    os.makedirs(output_path, exist_ok=True)
    
    output_file = os.path.join(output_path, "model.safetensors")
    safetensors.torch.save_file(pytorch_state_dict, output_file)
    
    print(f"✓ 已保存到: {output_file}")
    
    # 5. 验证
    print()
    print("✅ 验证保存的checkpoint...")
    loaded = safetensors.torch.load_file(output_file)
    print(f"✓ 成功加载 {len(loaded)} 个参数")
    
    # 计算总参数量
    total_params = sum(p.numel() for p in loaded.values())
    print(f"✓ 总参数量: {total_params:,} ({total_params/1e9:.2f}B)")
    
    print()
    print("=" * 60)
    print("✅ 转换完成！")
    print("=" * 60)
    print()
    print("📝 下一步:")
    print("1. 更新 scripts/run_distributed_train.sh 中的 OPENPI_CHECKPOINT 路径")
    print(f"   OPENPI_CHECKPOINT=\"{output_path}\"")
    print("2. 运行训练: bash scripts/run_distributed_train.sh 8")

if __name__ == "__main__":
    main()

"""
方案C：简化的JAX到PyTorch权重转换
只转换OpenPI的关键权重，跳过复杂的Orbax API
"""

import os
import pathlib
import numpy as np
import torch
import orbax.checkpoint as ocp
import jax
from flax import traverse_util
import safetensors.torch

def load_jax_checkpoint_simple(checkpoint_dir):
    """
    使用简化的方法加载JAX checkpoint
    """
    checkpoint_dir = pathlib.Path(checkpoint_dir)
    params_path = checkpoint_dir / "params"
    
    print(f"📂 加载 JAX checkpoint: {params_path}")
    
    # 使用Orbax直接restore，不依赖metadata结构
    with ocp.PyTreeCheckpointer() as ckptr:
        # 直接restore整个checkpoint
        restored = ckptr.restore(params_path)
        print(f"✓ Checkpoint 加载成功")
        print(f"  类型: {type(restored)}")
        
        # 打印顶层keys
        if isinstance(restored, dict):
            print(f"  顶层keys: {list(restored.keys())}")
        
        return restored

def flatten_jax_params(params):
    """
    将JAX参数树展平为字典
    """
    flat_params = traverse_util.flatten_dict(params, sep='/')
    
    # 移除 'value' 后缀（如果存在）
    cleaned_params = {}
    for key, value in flat_params.items():
        if isinstance(key, tuple):
            key_str = '/'.join(key)
        else:
            key_str = str(key)
        
        # 移除 /value 后缀
        if key_str.endswith('/value'):
            key_str = key_str[:-6]
        
        cleaned_params[key_str] = value
    
    return cleaned_params

def convert_jax_to_pytorch_tensor(jax_array):
    """
    将JAX/NumPy数组转换为PyTorch tensor
    """
    if isinstance(jax_array, jax.Array):
        np_array = np.array(jax_array)
    else:
        np_array = jax_array
    
    return torch.from_numpy(np_array)

def main():
    # 配置
    jax_checkpoint = "/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero"
    output_path = "/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero_pytorch"
    
    print("=" * 60)
    print("🔄 简化的 JAX → PyTorch 权重转换")
    print("=" * 60)
    print(f"📥 输入: {jax_checkpoint}")
    print(f"📤 输出: {output_path}")
    print()
    
    # 1. 加载JAX checkpoint
    try:
        jax_params = load_jax_checkpoint_simple(jax_checkpoint)
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print()
    
    # 2. 展平参数
    print("📊 展平参数树...")
    flat_params = flatten_jax_params(jax_params)
    print(f"✓ 找到 {len(flat_params)} 个参数")
    
    # 打印前10个参数名
    print("\n前10个参数:")
    for i, key in enumerate(list(flat_params.keys())[:10]):
        shape = flat_params[key].shape if hasattr(flat_params[key], 'shape') else 'N/A'
        print(f"  {i+1}. {key}: {shape}")
    
    print()
    
    # 3. 转换为PyTorch格式
    print("🔄 转换为 PyTorch tensors...")
    pytorch_state_dict = {}
    
    for key, value in flat_params.items():
        try:
            pytorch_state_dict[key] = convert_jax_to_pytorch_tensor(value)
        except Exception as e:
            print(f"⚠️  跳过 {key}: {e}")
    
    print(f"✓ 成功转换 {len(pytorch_state_dict)} 个参数")
    
    # 4. 保存为safetensors格式
    print()
    print("💾 保存 PyTorch checkpoint...")
    os.makedirs(output_path, exist_ok=True)
    
    output_file = os.path.join(output_path, "model.safetensors")
    safetensors.torch.save_file(pytorch_state_dict, output_file)
    
    print(f"✓ 已保存到: {output_file}")
    
    # 5. 验证
    print()
    print("✅ 验证保存的checkpoint...")
    loaded = safetensors.torch.load_file(output_file)
    print(f"✓ 成功加载 {len(loaded)} 个参数")
    
    # 计算总参数量
    total_params = sum(p.numel() for p in loaded.values())
    print(f"✓ 总参数量: {total_params:,} ({total_params/1e9:.2f}B)")
    
    print()
    print("=" * 60)
    print("✅ 转换完成！")
    print("=" * 60)
    print()
    print("📝 下一步:")
    print("1. 更新 scripts/run_distributed_train.sh 中的 OPENPI_CHECKPOINT 路径")
    print(f"   OPENPI_CHECKPOINT=\"{output_path}\"")
    print("2. 运行训练: bash scripts/run_distributed_train.sh 8")

if __name__ == "__main__":
    main()

"""
方案C：简化的JAX到PyTorch权重转换
只转换OpenPI的关键权重，跳过复杂的Orbax API
"""

import os
import pathlib
import numpy as np
import torch
import orbax.checkpoint as ocp
import jax
from flax import traverse_util
import safetensors.torch

def load_jax_checkpoint_simple(checkpoint_dir):
    """
    使用简化的方法加载JAX checkpoint
    """
    checkpoint_dir = pathlib.Path(checkpoint_dir)
    params_path = checkpoint_dir / "params"
    
    print(f"📂 加载 JAX checkpoint: {params_path}")
    
    # 使用Orbax直接restore，不依赖metadata结构
    with ocp.PyTreeCheckpointer() as ckptr:
        # 直接restore整个checkpoint
        restored = ckptr.restore(params_path)
        print(f"✓ Checkpoint 加载成功")
        print(f"  类型: {type(restored)}")
        
        # 打印顶层keys
        if isinstance(restored, dict):
            print(f"  顶层keys: {list(restored.keys())}")
        
        return restored

def flatten_jax_params(params):
    """
    将JAX参数树展平为字典
    """
    flat_params = traverse_util.flatten_dict(params, sep='/')
    
    # 移除 'value' 后缀（如果存在）
    cleaned_params = {}
    for key, value in flat_params.items():
        if isinstance(key, tuple):
            key_str = '/'.join(key)
        else:
            key_str = str(key)
        
        # 移除 /value 后缀
        if key_str.endswith('/value'):
            key_str = key_str[:-6]
        
        cleaned_params[key_str] = value
    
    return cleaned_params

def convert_jax_to_pytorch_tensor(jax_array):
    """
    将JAX/NumPy数组转换为PyTorch tensor
    """
    if isinstance(jax_array, jax.Array):
        np_array = np.array(jax_array)
    else:
        np_array = jax_array
    
    return torch.from_numpy(np_array)

def main():
    # 配置
    jax_checkpoint = "/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero"
    output_path = "/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero_pytorch"
    
    print("=" * 60)
    print("🔄 简化的 JAX → PyTorch 权重转换")
    print("=" * 60)
    print(f"📥 输入: {jax_checkpoint}")
    print(f"📤 输出: {output_path}")
    print()
    
    # 1. 加载JAX checkpoint
    try:
        jax_params = load_jax_checkpoint_simple(jax_checkpoint)
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print()
    
    # 2. 展平参数
    print("📊 展平参数树...")
    flat_params = flatten_jax_params(jax_params)
    print(f"✓ 找到 {len(flat_params)} 个参数")
    
    # 打印前10个参数名
    print("\n前10个参数:")
    for i, key in enumerate(list(flat_params.keys())[:10]):
        shape = flat_params[key].shape if hasattr(flat_params[key], 'shape') else 'N/A'
        print(f"  {i+1}. {key}: {shape}")
    
    print()
    
    # 3. 转换为PyTorch格式
    print("🔄 转换为 PyTorch tensors...")
    pytorch_state_dict = {}
    
    for key, value in flat_params.items():
        try:
            pytorch_state_dict[key] = convert_jax_to_pytorch_tensor(value)
        except Exception as e:
            print(f"⚠️  跳过 {key}: {e}")
    
    print(f"✓ 成功转换 {len(pytorch_state_dict)} 个参数")
    
    # 4. 保存为safetensors格式
    print()
    print("💾 保存 PyTorch checkpoint...")
    os.makedirs(output_path, exist_ok=True)
    
    output_file = os.path.join(output_path, "model.safetensors")
    safetensors.torch.save_file(pytorch_state_dict, output_file)
    
    print(f"✓ 已保存到: {output_file}")
    
    # 5. 验证
    print()
    print("✅ 验证保存的checkpoint...")
    loaded = safetensors.torch.load_file(output_file)
    print(f"✓ 成功加载 {len(loaded)} 个参数")
    
    # 计算总参数量
    total_params = sum(p.numel() for p in loaded.values())
    print(f"✓ 总参数量: {total_params:,} ({total_params/1e9:.2f}B)")
    
    print()
    print("=" * 60)
    print("✅ 转换完成！")
    print("=" * 60)
    print()
    print("📝 下一步:")
    print("1. 更新 scripts/run_distributed_train.sh 中的 OPENPI_CHECKPOINT 路径")
    print(f"   OPENPI_CHECKPOINT=\"{output_path}\"")
    print("2. 运行训练: bash scripts/run_distributed_train.sh 8")

if __name__ == "__main__":
    main()

"""
方案C：简化的JAX到PyTorch权重转换
只转换OpenPI的关键权重，跳过复杂的Orbax API
"""

import os
import pathlib
import numpy as np
import torch
import orbax.checkpoint as ocp
import jax
from flax import traverse_util
import safetensors.torch

def load_jax_checkpoint_simple(checkpoint_dir):
    """
    使用简化的方法加载JAX checkpoint
    """
    checkpoint_dir = pathlib.Path(checkpoint_dir)
    params_path = checkpoint_dir / "params"
    
    print(f"📂 加载 JAX checkpoint: {params_path}")
    
    # 使用Orbax直接restore，不依赖metadata结构
    with ocp.PyTreeCheckpointer() as ckptr:
        # 直接restore整个checkpoint
        restored = ckptr.restore(params_path)
        print(f"✓ Checkpoint 加载成功")
        print(f"  类型: {type(restored)}")
        
        # 打印顶层keys
        if isinstance(restored, dict):
            print(f"  顶层keys: {list(restored.keys())}")
        
        return restored

def flatten_jax_params(params):
    """
    将JAX参数树展平为字典
    """
    flat_params = traverse_util.flatten_dict(params, sep='/')
    
    # 移除 'value' 后缀（如果存在）
    cleaned_params = {}
    for key, value in flat_params.items():
        if isinstance(key, tuple):
            key_str = '/'.join(key)
        else:
            key_str = str(key)
        
        # 移除 /value 后缀
        if key_str.endswith('/value'):
            key_str = key_str[:-6]
        
        cleaned_params[key_str] = value
    
    return cleaned_params

def convert_jax_to_pytorch_tensor(jax_array):
    """
    将JAX/NumPy数组转换为PyTorch tensor
    """
    if isinstance(jax_array, jax.Array):
        np_array = np.array(jax_array)
    else:
        np_array = jax_array
    
    return torch.from_numpy(np_array)

def main():
    # 配置
    jax_checkpoint = "/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero"
    output_path = "/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero_pytorch"
    
    print("=" * 60)
    print("🔄 简化的 JAX → PyTorch 权重转换")
    print("=" * 60)
    print(f"📥 输入: {jax_checkpoint}")
    print(f"📤 输出: {output_path}")
    print()
    
    # 1. 加载JAX checkpoint
    try:
        jax_params = load_jax_checkpoint_simple(jax_checkpoint)
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print()
    
    # 2. 展平参数
    print("📊 展平参数树...")
    flat_params = flatten_jax_params(jax_params)
    print(f"✓ 找到 {len(flat_params)} 个参数")
    
    # 打印前10个参数名
    print("\n前10个参数:")
    for i, key in enumerate(list(flat_params.keys())[:10]):
        shape = flat_params[key].shape if hasattr(flat_params[key], 'shape') else 'N/A'
        print(f"  {i+1}. {key}: {shape}")
    
    print()
    
    # 3. 转换为PyTorch格式
    print("🔄 转换为 PyTorch tensors...")
    pytorch_state_dict = {}
    
    for key, value in flat_params.items():
        try:
            pytorch_state_dict[key] = convert_jax_to_pytorch_tensor(value)
        except Exception as e:
            print(f"⚠️  跳过 {key}: {e}")
    
    print(f"✓ 成功转换 {len(pytorch_state_dict)} 个参数")
    
    # 4. 保存为safetensors格式
    print()
    print("💾 保存 PyTorch checkpoint...")
    os.makedirs(output_path, exist_ok=True)
    
    output_file = os.path.join(output_path, "model.safetensors")
    safetensors.torch.save_file(pytorch_state_dict, output_file)
    
    print(f"✓ 已保存到: {output_file}")
    
    # 5. 验证
    print()
    print("✅ 验证保存的checkpoint...")
    loaded = safetensors.torch.load_file(output_file)
    print(f"✓ 成功加载 {len(loaded)} 个参数")
    
    # 计算总参数量
    total_params = sum(p.numel() for p in loaded.values())
    print(f"✓ 总参数量: {total_params:,} ({total_params/1e9:.2f}B)")
    
    print()
    print("=" * 60)
    print("✅ 转换完成！")
    print("=" * 60)
    print()
    print("📝 下一步:")
    print("1. 更新 scripts/run_distributed_train.sh 中的 OPENPI_CHECKPOINT 路径")
    print(f"   OPENPI_CHECKPOINT=\"{output_path}\"")
    print("2. 运行训练: bash scripts/run_distributed_train.sh 8")

if __name__ == "__main__":
    main()
