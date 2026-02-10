#!/usr/bin/env python3
"""
测试 LIBERO RLDS 数据集加载
验证数据格式和维度是否正确
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from openpi.training.libero_rlds_dataset import LiberoRldsDataset
import numpy as np


def test_libero_dataset():
    print("=" * 80)
    print("测试 LIBERO RLDS 数据集加载")
    print("=" * 80)
    
    # 数据集路径
    data_dir = "/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/libero"
    
    print(f"\n📂 数据目录: {data_dir}")
    
    # 创建数据集
    print("\n🔄 创建数据集...")
    dataset = LiberoRldsDataset(
        data_dir=data_dir,
        batch_size=2,
        shuffle=True,
        action_chunk_size=8,
        shuffle_buffer_size=1000,  # 小一点的 buffer 用于测试
        dataset_names=[
            "libero_10_no_noops",
            "libero_goal_no_noops",
            "libero_object_no_noops",
            "libero_spatial_no_noops",
        ]
    )
    
    print("✓ 数据集创建成功")
    
    # 测试迭代
    print("\n🔍 测试数据加载...")
    data_iter = iter(dataset)
    
    for i in range(3):
        print(f"\n--- Batch {i+1} ---")
        batch = next(data_iter)
        
        # 检查数据结构
        print(f"Keys: {batch.keys()}")
        
        # 检查 observation
        obs = batch['observation']
        print(f"Observation keys: {obs.keys()}")
        print(f"  - image shape: {obs['image'].shape}")
        print(f"  - wrist_image shape: {obs['wrist_image'].shape}")
        print(f"  - state shape: {obs['state'].shape}")
        
        # 检查 actions
        actions = batch['actions']
        print(f"Actions shape: {actions.shape}")
        
        # 检查 prompt
        prompts = batch['prompt']
        print(f"Prompts: {len(prompts)} samples")
        if len(prompts) > 0:
            # 解码第一个 prompt
            prompt_0 = prompts[0]
            if isinstance(prompt_0, bytes):
                prompt_0 = prompt_0.decode('utf-8')
            print(f"  - Example prompt: {prompt_0}")
        
        # 检查数据类型和范围
        print(f"\n数据统计:")
        print(f"  - image dtype: {obs['image'].dtype}, range: [{obs['image'].min():.2f}, {obs['image'].max():.2f}]")
        print(f"  - actions dtype: {actions.dtype}, range: [{actions.min():.2f}, {actions.max():.2f}]")
        print(f"  - state dtype: {obs['state'].dtype}, range: [{obs['state'].min():.2f}, {obs['state'].max():.2f}]")
    
    print("\n" + "=" * 80)
    print("✅ 数据集测试通过！")
    print("=" * 80)


if __name__ == "__main__":
    try:
        test_libero_dataset()
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

