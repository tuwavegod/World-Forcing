#!/usr/bin/env python3
"""
OpenPI + Ctrl-World Alignment Training Script
使用 Ctrl-World 的 VAE 来编码图像，监督 OpenPI 的中间特征
在 LIBERO RLDS 数据集上训练
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import numpy as np
from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, "/SSD_DISK/users/wangyuang/Ctrl-World")

# 导入 OpenPI 模型
from openpi.models_pytorch.pi0_align_pytorch_svd import Pi0AlignPyTorchSVD

# 导入 Ctrl-World 的 VAE
from diffusers import AutoencoderKLTemporalDecoder

# 导入 LIBERO RLDS 数据集
from openpi.training.libero_rlds_dataset import LiberoRldsDataset

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class LiberoDatasetWrapper:
    """
    包装 LIBERO RLDS 数据集，将其转换为训练所需的格式
    RLDS 数据集返回的是 numpy 数组，需要转换为 torch tensor
    """
    
    def __init__(self, rlds_dataset, history_len=1, pred_horizon=8):
        self.rlds_dataset = rlds_dataset
        self.history_len = history_len
        self.pred_horizon = pred_horizon
    
    def __iter__(self):
        """迭代 RLDS 数据集并转换格式"""
        for batch in self.rlds_dataset:
            # batch 包含:
            # - observation: dict with 'image', 'wrist_image', 'state'
            # - actions: (B, action_chunk_size, 7)
            # - prompt: (B,) text instructions
            
            # 提取数据
            images = batch['observation']['image']  # (B, H, W, C)
            wrist_images = batch['observation']['wrist_image']  # (B, H, W, C)
            states = batch['observation']['state']  # (B, 8)
            actions = batch['actions']  # (B, action_chunk_size, 7)
            prompts = batch['prompt']  # (B,)
            
            # 转换为 torch tensor 并调整维度
            # 图像从 (B, H, W, C) -> (B, C, H, W)
            images_tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
            wrist_images_tensor = torch.from_numpy(wrist_images).permute(0, 3, 1, 2).float() / 255.0
            actions_tensor = torch.from_numpy(actions).float()
            states_tensor = torch.from_numpy(states).float()
            
            # 解码 prompts (从 bytes 到 string)
            if isinstance(prompts[0], bytes):
                prompts = [p.decode('utf-8') if isinstance(p, bytes) else p for p in prompts]
            
            # 构造训练格式
            # 对于 LIBERO，我们只有当前帧，所以 history 就是当前帧
            # future 帧我们用 action chunk 来预测
            batch_size = images_tensor.shape[0]
            
            # 为了匹配训练代码的期望格式，我们需要:
            # - primary: (B, history_len, C, H, W) - 历史图像
            # - future: (B, pred_horizon, C, H, W) - 未来图像（我们没有，用当前图像重复）
            
            # 使用当前图像作为 history
            primary_images = images_tensor.unsqueeze(1)  # (B, 1, C, H, W)
            
            # 对于 future，我们没有真实的未来帧，但我们有 action chunk
            # 这里我们用当前图像重复作为占位符
            # 实际上，我们主要关心的是 action prediction，而不是图像预测
            future_images = images_tensor.unsqueeze(1).repeat(1, self.pred_horizon, 1, 1, 1)
            
            yield {
                'images': {
                    'primary': primary_images,
                    'future': future_images,
                },
                'wrist_images': wrist_images_tensor,
                'states': states_tensor,
                'actions': actions_tensor[:, :self.pred_horizon],  # 只取前 pred_horizon 个动作
                'prompts': prompts,
            }


class AlignmentProjector(nn.Module):
    """将OpenPI特征投影到Ctrl-World latent空间"""
    
    def __init__(self, openpi_dim=1152, latent_channels=4, latent_h=72, latent_w=128):
        super().__init__()
        self.latent_channels = latent_channels
        self.latent_h = latent_h
        self.latent_w = latent_w
        
        self.proj = nn.Sequential(
            nn.Linear(openpi_dim, 2048),
            nn.GELU(),
            nn.Linear(2048, latent_channels * latent_h * latent_w),
        )
    
    def forward(self, openpi_features):
        # 从 BaseModelOutputWithPooling 中提取张量
        if hasattr(openpi_features, 'last_hidden_state'):
            features = openpi_features.last_hidden_state
        elif hasattr(openpi_features, 'hidden_states'):
            features = openpi_features.hidden_states
        else:
            features = openpi_features
        
        # 池化
        pooled = features.mean(dim=1)
        
        # 投影并reshape
        flat_latents = self.proj(pooled)
        B = flat_latents.shape[0]
        latents = flat_latents.view(B, self.latent_channels, self.latent_h, self.latent_w)
        return latents


def encode_images_to_latents(images, vae):
    """使用VAE将图像编码为latents"""
    B, T, C, H, W = images.shape
    images_flat = images.reshape(B * T, C, H, W)
    
    # 调整到VAE期望的尺寸
    images_resized = F.interpolate(images_flat, size=(576, 1024), mode='bilinear', align_corners=False)
    
    # 编码
    with torch.no_grad():
        latent_dist = vae.encode(images_resized).latent_dist
        latents = latent_dist.sample()
        latents = latents * vae.config.scaling_factor
    
    # Reshape回
    latent_shape = latents.shape
    latents = latents.reshape(B, T, latent_shape[1], latent_shape[2], latent_shape[3])
    
    return latents


def compute_alignment_loss(openpi_features, ctrl_world_latents, projector):
    """计算对齐损失"""
    projected_latents = projector(openpi_features)
    target_latents = ctrl_world_latents[:, 0]
    loss = F.mse_loss(projected_latents, target_latents)
    return loss


def setup_distributed():
    """设置分布式训练"""
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        rank = 0
        world_size = 1
        local_rank = 0
    
    if world_size > 1:
        if not dist.is_initialized():
            dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    
    return rank, world_size, local_rank


def main():
    parser = argparse.ArgumentParser()
    # 基础路径参数
    parser.add_argument("--output_dir", type=str, default="./checkpoints/alignment_training")
    parser.add_argument("--data_dir", type=str, required=True, help="LIBERO RLDS dataset directory")
    parser.add_argument("--openpi_checkpoint", type=str, default="")
    parser.add_argument("--ctrl_world_checkpoint", type=str, default="")
    parser.add_argument("--svd_path", type=str, default=None, help="Path to SVD model")
    parser.add_argument("--clip_path", type=str, default=None, help="Path to CLIP model")

    # 训练超参数
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per GPU")
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--num_steps", type=int, default=None, help="Total training steps (overrides num_epochs)")
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--align_coeff", type=float, default=0.5, help="Alignment loss coefficient")
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    
    # 日志与保存
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--log_steps", type=int, default=10)
    
    # 模型结构参数
    parser.add_argument("--history_len", type=int, default=1)
    parser.add_argument("--pred_horizon", type=int, default=8)
    
    args = parser.parse_args()
    
    # 设置分布式
    rank, world_size, local_rank = setup_distributed()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    
    if is_main:
        logger.info("=" * 80)
        logger.info("🚀 OpenPI + Ctrl-World 对齐训练 (LIBERO RLDS)")
        logger.info("=" * 80)
        logger.info(f"World size: {world_size}, Device: {device}")
        os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. 加载 OpenPI
    if is_main:
        logger.info("\n📦 加载 OpenPI 模型...")
    
    openpi_model = Pi0AlignPyTorchSVD(
        pretrained_path=args.openpi_checkpoint if args.openpi_checkpoint else None,
        history_len=args.history_len,
        pred_horizon=args.pred_horizon,
        action_dim=7,
        use_float32=False
    ).to(device, dtype=torch.bfloat16)
    
    if is_main:
        params = sum(p.numel() for p in openpi_model.parameters())
        logger.info(f"✓ OpenPI 加载完成 ({params/1e9:.2f}B 参数)")
    
    # 2. 加载 Ctrl-World VAE
    if is_main:
        logger.info("\n📦 加载 Ctrl-World VAE...")
    
    # 注意：这里使用了你命令行中 svd_path 作为 VAE 加载源（如果提供）
    vae_source = args.svd_path if args.svd_path else "stabilityai/stable-video-diffusion-img2vid"
    
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        vae_source,
        subfolder="vae",
        torch_dtype=torch.float32
    ).to(device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    
    if is_main:
        logger.info(f"✓ VAE 加载完成 (Source: {vae_source})")
    
    # 3. 创建投影器
    projector = AlignmentProjector(
        openpi_dim=1152,
        latent_channels=4,
        latent_h=72,
        latent_w=128
    ).to(device, dtype=torch.bfloat16)
    
    if is_main:
        params = sum(p.numel() for p in projector.parameters())
        logger.info(f"✓ 投影器创建完成 ({params/1e6:.1f}M 参数)")
    
    # 4. DDP包装
    if world_size > 1:
        openpi_model = DDP(openpi_model, device_ids=[local_rank], bucket_cap_mb=25)
        projector = DDP(projector, device_ids=[local_rank])
        openpi_module = openpi_model.module
        projector_module = projector.module
    else:
        openpi_module = openpi_model
        projector_module = projector
    
    # 5. 创建 LIBERO RLDS 数据集
    if is_main:
        logger.info("\n📚 创建 LIBERO RLDS 数据集...")
    
    # 创建 RLDS 数据集
    # 注意：batch_size 在 RLDS 数据集内部处理
    # 对于 DDP，每个进程会获得相同的数据（因为 RLDS 数据集会自动 repeat）
    # 我们需要确保每个进程的 batch 是不同的
    rlds_batch_size = args.batch_size
    
    rlds_dataset = LiberoRldsDataset(
        data_dir=args.data_dir,
        batch_size=rlds_batch_size,
        shuffle=True,
        action_chunk_size=args.pred_horizon,
        shuffle_buffer_size=50_000,
        dataset_names=[
            "libero_10_no_noops",
            "libero_goal_no_noops",
            "libero_object_no_noops",
            "libero_spatial_no_noops",
        ]
    )
    
    # 包装为训练格式
    train_dataset = LiberoDatasetWrapper(
        rlds_dataset,
        history_len=args.history_len,
        pred_horizon=args.pred_horizon
    )
    
    if is_main:
        logger.info(f"✓ LIBERO 数据集创建完成")
        logger.info(f"  - 数据目录: {args.data_dir}")
        logger.info(f"  - Batch size: {rlds_batch_size}")
        logger.info(f"  - Action chunk size: {args.pred_horizon}")
    
    # 6. 优化器
    optimizer = torch.optim.AdamW(
        list(openpi_model.parameters()) + list(projector.parameters()),
        lr=args.learning_rate,
        weight_decay=0.01
    )
    
    # 7. 训练循环
    if is_main:
        logger.info("\n🎯 开始训练...")
        logger.info("=" * 80)
    
    global_step = 0
    openpi_model.train()
    projector.train()
    
    # RLDS 数据集是无限迭代的，所以我们基于 steps 而不是 epochs
    if args.num_steps is None:
        # 如果没有指定 num_steps，根据 num_epochs 估算
        # 假设每个 epoch 大约 1000 个 batch
        args.num_steps = args.num_epochs * 1000 // args.gradient_accumulation_steps
        if is_main:
            logger.info(f"未指定 num_steps，根据 {args.num_epochs} epochs 估算为 {args.num_steps} steps")
    
    if is_main:
        logger.info(f"目标训练步数: {args.num_steps}")
        logger.info(f"梯度累积步数: {args.gradient_accumulation_steps}")
        logger.info(f"有效 batch size: {args.batch_size * args.gradient_accumulation_steps * world_size}")
    
    epoch_loss = 0.0
    num_batches = 0
    
    # 直接迭代数据集（RLDS 数据集会无限循环）
    data_iter = iter(train_dataset)
    
    for batch_idx in range(args.num_steps * args.gradient_accumulation_steps):
        try:
            batch = next(data_iter)
            
            # 检查是否达到指定的 num_steps
            if global_step >= args.num_steps:
                break

            # 数据移到设备
            images = {k: v.to(device) for k, v in batch["images"].items()}
            actions = batch["actions"].to(device)
            
            # 准备输入
            history_images = images["primary"]  # (B, history_len, C, H, W)
            future_images = images["future"]    # (B, pred_horizon, C, H, W)
            
            # 编码图像为latents
            image_seq = torch.cat([history_images, future_images], dim=1)
            latents = encode_images_to_latents(image_seq, vae)
            pred_latents = latents[:, args.history_len:].to(dtype=torch.bfloat16)
            
            # 提取OpenPI特征
            openpi_features = openpi_module._get_openpi_hidden_states({
                "primary": history_images[:, -1].to(dtype=torch.bfloat16)
            })
            
            # 计算对齐损失
            align_loss = compute_alignment_loss(openpi_features, pred_latents, projector_module)
            
            # 损失系数
            total_loss = align_loss * args.align_coeff
            
            # 反向传播
            loss = total_loss / args.gradient_accumulation_steps
            loss.backward()
            
            if (batch_idx + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                
                if global_step % args.log_steps == 0 and is_main:
                    logger.info(f"Step {global_step}/{args.num_steps}: loss={total_loss.item():.4f}, align_loss={align_loss.item():.4f}")
                
                if global_step % args.save_steps == 0 and is_main:
                    checkpoint_path = os.path.join(args.output_dir, f"checkpoint-{global_step}.pt")
                    torch.save({
                        'global_step': global_step,
                        'openpi_state_dict': openpi_module.state_dict(),
                        'projector_state_dict': projector_module.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                    }, checkpoint_path)
                    logger.info(f"💾 保存检查点: {checkpoint_path}")
            
            epoch_loss += total_loss.item()
            num_batches += 1
            
        except Exception as e:
            logger.error(f"❌ Error at batch {batch_idx}, step {global_step}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if is_main:
        logger.info("\n" + "=" * 80)
        logger.info("✅ 训练完成！")
        logger.info("=" * 80)
        
        final_path = os.path.join(args.output_dir, "final_model.pt")
        torch.save({
            'openpi_state_dict': openpi_module.state_dict(),
            'projector_state_dict': projector_module.state_dict(),
        }, final_path)
        logger.info(f"💾 最终模型已保存: {final_path}")
    
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
