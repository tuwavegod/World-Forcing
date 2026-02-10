#!/usr/bin/env python3
"""
VLA + CtrlWorld 联合训练脚本 - 使用 RLDS Libero 数据集
基于 train_align_pytorch_svd.py 实现
使用 CtrlWorld 预测的未来帧 latents 作为监督信号，与 VLA 中间层特征对齐
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

import numpy as np
from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, "/SSD_DISK/users/wangyuang/Ctrl-World")

# 导入 OpenPI (VLA) 模型
from openpi.models_pytorch.pi0_align_pytorch_svd import Pi0AlignPyTorchSVD

# 导入 CtrlWorld 模型
from models.ctrl_world import CrtlWorld
from config import wm_args

# 导入 VAE
from diffusers import AutoencoderKLTemporalDecoder

# 导入数据加载器
from openpi.data.libero_rlds_dataset import create_libero_rlds_dataloader

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


class AlignmentProjector(nn.Module):
    """将 VLA 中间层特征投影到 CtrlWorld latent 空间"""
    
    def __init__(
        self, 
        vla_hidden_dim=1152,  # VLA vision encoder 输出维度
        latent_channels=4,     # VAE latent channels
        latent_h=72,           # latent height (576/8)
        latent_w=128           # latent width (1024/8)
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.latent_h = latent_h
        self.latent_w = latent_w
        
        # 投影网络：VLA特征 -> CtrlWorld latent空间
        self.proj = nn.Sequential(
            nn.Linear(vla_hidden_dim, 2048),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2048, 4096),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(4096, latent_channels * latent_h * latent_w),
        )
    
    def forward(self, vla_features):
        """
        Args:
            vla_features: VLA vision encoder 输出
        Returns:
            latents: shape (B, C, H, W)
        """
        # 提取特征张量
        if hasattr(vla_features, 'last_hidden_state'):
            features = vla_features.last_hidden_state
        elif hasattr(vla_features, 'hidden_states'):
            features = vla_features.hidden_states
        else:
            features = vla_features
        
        # 全局平均池化
        pooled = features.mean(dim=1)  # (B, D)
        
        # 投影并 reshape
        flat_latents = self.proj(pooled)  # (B, C*H*W)
        B = flat_latents.shape[0]
        latents = flat_latents.view(B, self.latent_channels, self.latent_h, self.latent_w)
        
        return latents


def encode_images_to_latents(images, vae, device):
    """
    使用 VAE 将图像编码为 latents
    
    Args:
        images: (B, T, C, H, W) 图像序列
        vae: VAE 模型
        device: 设备
    Returns:
        latents: (B, T, C_latent, H_latent, W_latent)
    """
    B, T, C, H, W = images.shape
    images_flat = images.reshape(B * T, C, H, W)
    
    # 调整到 VAE 期望的尺寸 (576, 1024)
    images_resized = F.interpolate(
        images_flat, 
        size=(576, 1024), 
        mode='bilinear', 
        align_corners=False
    )
    
    # 归一化到 [-1, 1]
    images_resized = images_resized * 2.0 - 1.0
    
    # 编码
    with torch.no_grad():
        images_resized = images_resized.to(vae.dtype)
        latent_dist = vae.encode(images_resized).latent_dist
        latents = latent_dist.sample()
        latents = latents * vae.config.scaling_factor
    
    # Reshape 回序列形式
    _, C_latent, H_latent, W_latent = latents.shape
    latents = latents.reshape(B, T, C_latent, H_latent, W_latent)
    
    return latents


def predict_future_latents_with_ctrlworld(
    history_images,
    history_actions,
    ctrl_world_model,
    vae,
    device,
    num_future_frames=5
):
    """
    使用 CtrlWorld 预测未来帧的 latents
    
    Args:
        history_images: (B, T_history, C, H, W) 历史图像
        history_actions: (B, T_history + T_future, action_dim) 历史和未来动作
        ctrl_world_model: CtrlWorld 模型
        vae: VAE 模型
        device: 设备
        num_future_frames: 预测的未来帧数
    Returns:
        pred_latents: (B, T_future, C_latent, H_latent, W_latent) 预测的未来帧 latents
    """
    B, T_history, C, H, W = history_images.shape
    
    # 1. 编码历史图像为 latents
    history_latents = encode_images_to_latents(history_images, vae, device)  # (B, T_history, 4, 72, 128)
    
    # 2. 准备 CtrlWorld 输入
    current_latent = history_latents[:, -1:, :, :, :]  # (B, 1, 4, 72, 128)
    
    with torch.no_grad():
        # 3. 准备条件
        condition_latent = current_latent.squeeze(1)  # (B, 4, 72, 128)
        
        # 4. 初始化噪声
        noise_shape = (B, num_future_frames, 4, 72, 128)
        latents = torch.randn(noise_shape, device=device, dtype=ctrl_world_model.unet.dtype)
        
        # 5. 准备动作条件
        action_hidden = ctrl_world_model.action_encoder(
            history_actions.to(device).to(ctrl_world_model.unet.dtype),
            texts=None,
            text_tokinizer=None,
            text_encoder=None,
            frame_level_cond=ctrl_world_model.args.frame_level_cond
        )
        
        # 6. 准备输入
        total_frames = T_history + num_future_frames
        condition_latent_expanded = condition_latent.unsqueeze(1).repeat(1, total_frames, 1, 1, 1)
        
        # 拼接历史和未来
        input_latents = torch.cat([
            history_latents.to(ctrl_world_model.unet.dtype),
            latents
        ], dim=1)  # (B, T_history + T_future, 4, 72, 128)
        
        # 拼接条件 latent（channel-wise）
        input_latents = torch.cat([
            input_latents,
            condition_latent_expanded / vae.config.scaling_factor
        ], dim=2)  # (B, T, 8, 72, 128)
        
        # 7. 准备时间 ID
        motion_bucket_id = ctrl_world_model.args.motion_bucket_id
        fps = ctrl_world_model.args.fps
        noise_aug_strength = 0.0
        added_time_ids = ctrl_world_model.pipeline._get_add_time_ids(
            fps, motion_bucket_id, noise_aug_strength,
            action_hidden.dtype, B, 1, False
        ).to(device)
        
        # 8. UNet 前向
        timestep = torch.tensor([0], device=device)
        model_output = ctrl_world_model.unet(
            input_latents,
            timestep,
            encoder_hidden_states=action_hidden,
            added_time_ids=added_time_ids,
            frame_level_cond=ctrl_world_model.args.frame_level_cond
        ).sample
        
        # 9. 提取预测的未来帧 latents
        pred_latents = model_output[:, T_history:, :, :, :]  # (B, T_future, 4, 72, 128)
    
    return pred_latents


def compute_alignment_loss(vla_features, target_latents, projector):
    """
    计算对齐损失
    
    Args:
        vla_features: VLA 中间层特征
        target_latents: CtrlWorld 预测的 latents (B, C, H, W)
        projector: 投影器
    Returns:
        loss: 对齐损失
    """
    # 投影 VLA 特征到 latent 空间
    projected_latents = projector(vla_features)  # (B, C, H, W)
    
    # 计算 MSE loss
    loss = F.mse_loss(projected_latents, target_latents)
    
    return loss


def train_one_step(
    batch,
    vla_model,
    ctrl_world_model,
    projector,
    vae,
    optimizer,
    device,
    args,
    scaler=None
):
    """
    训练一步
    
    Returns:
        Dict with losses
    """
    # 数据移到设备
    # RLDS 数据格式: images 是 dict，包含不同相机视角
    images_dict = batch['images']
    
    # 选择主相机视角（优先级：agentview_image > primary > 第一个可用的）
    if 'agentview_image' in images_dict:
        images = images_dict['agentview_image'].to(device)
    elif 'primary' in images_dict:
        images = images_dict['primary'].to(device)
    else:
        # 使用第一个可用的相机
        images = list(images_dict.values())[0].to(device)
    
    actions = batch['actions'].to(device)  # (B, action_horizon, action_dim)
    history_actions = batch['history_actions'].to(device)  # (B, T, action_dim)
    instructions = batch['instruction']
    
    B, T, C, H, W = images.shape
    T_history = args.history_len
    T_future = args.future_len
    
    # 分离历史和未来图像
    history_images = images[:, :T_history, :, :, :]  # (B, T_history, C, H, W)
    future_images = images[:, T_history:, :, :, :]   # (B, T_future, C, H, W)
    
    # ========== 第一步：使用 CtrlWorld 预测未来帧 latents（冻结） ==========
    with torch.no_grad():
        pred_latents = predict_future_latents_with_ctrlworld(
            history_images,
            history_actions,
            ctrl_world_model,
            vae,
            device,
            num_future_frames=T_future
        )  # (B, T_future, 4, 72, 128)
        
        # 取第一帧作为监督信号
        target_latent = pred_latents[:, 0, :, :, :].to(torch.float32)  # (B, 4, 72, 128)
    
    # ========== 第二步：VLA 前向传播 ==========
    # 使用最后一帧历史图像作为当前观察
    current_observation = history_images[:, -1, :, :, :]  # (B, C, H, W)
    
    # 提取 VLA 中间层特征
    vla_features = vla_model._get_openpi_hidden_states({
        "primary": current_observation
    })
    
    # ========== 第三步：计算损失 ==========
    # 对齐损失：VLA 特征 vs CtrlWorld latents
    align_loss = compute_alignment_loss(vla_features, target_latent, projector)
    
    # 动作损失（占位符，当前模型可能没有 action head）
    action_loss = torch.tensor(0.0, device=device)
    
    # 总损失
    total_loss = (
        args.action_loss_coeff * action_loss +
        args.align_loss_coeff * align_loss
    )
    
    # ========== 第四步：反向传播 ==========
    optimizer.zero_grad()
    
    if scaler is not None:
        # 混合精度训练
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            list(vla_model.parameters()) + list(projector.parameters()),
            args.grad_clip
        )
        scaler.step(optimizer)
        scaler.update()
    else:
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(vla_model.parameters()) + list(projector.parameters()),
            args.grad_clip
        )
        optimizer.step()
    
    return {
        'total_loss': total_loss.item(),
        'action_loss': action_loss.item(),
        'align_loss': align_loss.item(),
    }


def main():
    parser = argparse.ArgumentParser(description="VLA + CtrlWorld 联合训练 (RLDS Libero)")
    
    # 数据参数
    parser.add_argument("--data_dir", type=str, required=True, help="RLDS 数据集根目录")
    parser.add_argument("--dataset_names", type=str, default="libero_10_no_noops", 
                        help="数据集名称，逗号分隔")
    
    # 模型参数
    parser.add_argument("--history_len", type=int, default=6, help="历史帧数")
    parser.add_argument("--future_len", type=int, default=5, help="未来帧数")
    parser.add_argument("--action_horizon", type=int, default=10, help="动作预测长度")
    parser.add_argument("--action_dim", type=int, default=7, help="动作维度")
    
    # 训练参数
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_steps", type=int, default=10000)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    
    # 损失系数
    parser.add_argument("--action_loss_coeff", type=float, default=1.0)
    parser.add_argument("--align_loss_coeff", type=float, default=1.0)
    
    # 检查点和日志
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints/vla_ctrlworld_rlds")
    parser.add_argument("--log_dir", type=str, default="./logs/vla_ctrlworld_rlds")
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--log_interval", type=int, default=10)
    
    # 模型路径
    parser.add_argument("--openpi_checkpoint_path", type=str, default="")
    parser.add_argument("--ctrl_world_checkpoint_path", type=str, required=True)
    
    # 其他
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", action="store_true", help="使用混合精度训练")
    parser.add_argument("--resume_from", type=str, default="", help="从检查点恢复训练")
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 创建目录
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info("=" * 80)
    logger.info("🚀 VLA + CtrlWorld 联合训练 (RLDS Libero)")
    logger.info("=" * 80)
    logger.info(f"设备: {device}")
    logger.info(f"数据目录: {args.data_dir}")
    logger.info(f"数据集: {args.dataset_names}")
    logger.info(f"批次大小: {args.batch_size}")
    logger.info(f"训练步数: {args.num_steps}")
    logger.info(f"学习率: {args.learning_rate}")
    logger.info(f"历史帧数: {args.history_len}")
    logger.info(f"未来帧数: {args.future_len}")
    logger.info(f"动作损失系数: {args.action_loss_coeff}")
    logger.info(f"对齐损失系数: {args.align_loss_coeff}")
    logger.info("=" * 80)
    
    # ========== 1. 加载 VLA 模型 ==========
    logger.info("\n📦 加载 VLA (OpenPI) 模型...")
    vla_model = Pi0AlignPyTorchSVD(
        pretrained_path=args.openpi_checkpoint_path if args.openpi_checkpoint_path else None,
        history_len=args.history_len,
        pred_horizon=args.action_horizon,
        action_dim=args.action_dim,
        use_float32=True
    ).to(device)
    vla_model.train()
    
    vla_params = sum(p.numel() for p in vla_model.parameters())
    logger.info(f"✓ VLA 模型加载完成 ({vla_params/1e9:.2f}B 参数)")
    
    # ========== 2. 加载 CtrlWorld 模型（冻结） ==========
    logger.info("\n📦 加载 CtrlWorld 模型...")
    
    # 创建 CtrlWorld 配置
    ctrl_world_args = wm_args()
    ctrl_world_args.num_history = args.history_len
    ctrl_world_args.num_frames = args.future_len
    ctrl_world_args.action_dim = args.action_dim
    
    ctrl_world_model = CrtlWorld(ctrl_world_args).to(device)
    
    # 加载预训练权重
    if os.path.exists(args.ctrl_world_checkpoint_path):
        logger.info(f"从 {args.ctrl_world_checkpoint_path} 加载 CtrlWorld 权重...")
        try:
            checkpoint = torch.load(args.ctrl_world_checkpoint_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                ctrl_world_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                ctrl_world_model.load_state_dict(checkpoint, strict=False)
            logger.info("✓ CtrlWorld 权重加载完成")
        except Exception as e:
            logger.warning(f"⚠️  加载失败: {e}")
            logger.warning("⚠️  使用随机初始化的 CtrlWorld（不推荐）")
    else:
        logger.error(f"❌ CtrlWorld 检查点不存在: {args.ctrl_world_checkpoint_path}")
        raise FileNotFoundError(f"CtrlWorld checkpoint not found: {args.ctrl_world_checkpoint_path}")
    
    # 冻结 CtrlWorld
    ctrl_world_model.eval()
    for param in ctrl_world_model.parameters():
        param.requires_grad = False
    
    logger.info("✓ CtrlWorld 模型已冻结")
    
    # ========== 3. 加载 VAE ==========
    logger.info("\n📦 加载 VAE...")
    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        "stabilityai/stable-video-diffusion-img2vid",
        subfolder="vae",
        torch_dtype=torch.bfloat16
    ).to(device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    
    logger.info("✓ VAE 加载完成")
    
    # ========== 4. 创建投影器 ==========
    logger.info("\n📦 创建对齐投影器...")
    projector = AlignmentProjector(
        vla_hidden_dim=1152,
        latent_channels=4,
        latent_h=72,
        latent_w=128
    ).to(device)
    projector.train()
    
    projector_params = sum(p.numel() for p in projector.parameters())
    logger.info(f"✓ 投影器创建完成 ({projector_params/1e6:.1f}M 参数)")
    
    # ========== 5. 创建数据集 ==========
    logger.info("\n📚 创建 RLDS 数据集...")
    
    dataset_names = args.dataset_names.split(',')
    
    try:
        train_dataset = create_libero_rlds_dataloader(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            shuffle=True,
            history_len=args.history_len,
            future_len=args.future_len,
            action_horizon=args.action_horizon,
            image_size=(224, 224),
            camera_names=["agentview_image", "eye_in_hand_image"],
            shuffle_buffer_size=10000,
            dataset_names=dataset_names,
        )
        logger.info(f"✓ RLDS 数据集创建完成")
    except Exception as e:
        logger.error(f"❌ 数据集加载失败: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    # ========== 6. 创建优化器 ==========
    logger.info("\n🔧 创建优化器...")
    
    optimizer = torch.optim.AdamW(
        list(vla_model.parameters()) + list(projector.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999)
    )
    
    # 学习率调度器（带 warmup）
    def lr_lambda(step):
        if step < args.warmup_steps:
            return step / args.warmup_steps
        return 1.0
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    logger.info("✓ 优化器创建完成")
    
    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler() if args.mixed_precision else None
    if args.mixed_precision:
        logger.info("✓ 启用混合精度训练")
    
    # ========== 7. 恢复训练（如果指定） ==========
    global_step = 0
    if args.resume_from and os.path.exists(args.resume_from):
        logger.info(f"\n📂 从检查点恢复训练: {args.resume_from}")
        checkpoint = torch.load(args.resume_from, map_location=device)
        vla_model.load_state_dict(checkpoint['vla_state_dict'])
        projector.load_state_dict(checkpoint['projector_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        global_step = checkpoint['global_step']
        logger.info(f"✓ 从步骤 {global_step} 恢复训练")
    
    # ========== 8. TensorBoard ==========
    writer = SummaryWriter(args.log_dir)
    
    # ========== 9. 训练循环 ==========
    logger.info("\n🎯 开始训练...")
    logger.info("=" * 80)
    
    data_iter = iter(train_dataset)
    
    pbar = tqdm(initial=global_step, total=args.num_steps, desc="训练进度")
    
    while global_step < args.num_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_dataset)
            batch = next(data_iter)
        except Exception as e:
            logger.error(f"❌ 数据加载错误: {e}")
            import traceback
            traceback.print_exc()
            continue
        
        try:
            # 训练一步
            losses = train_one_step(
                batch,
                vla_model,
                ctrl_world_model,
                projector,
                vae,
                optimizer,
                device,
                args,
                scaler
            )
            
            scheduler.step()
            global_step += 1
            
            # 记录日志
            if global_step % args.log_interval == 0:
                lr = optimizer.param_groups[0]['lr']
                log_str = (
                    f"Step {global_step}/{args.num_steps} | "
                    f"Loss: {losses['total_loss']:.4f} | "
                    f"Action: {losses['action_loss']:.4f} | "
                    f"Align: {losses['align_loss']:.4f} | "
                    f"LR: {lr:.6f}"
                )
                logger.info(log_str)
                
                # TensorBoard
                writer.add_scalar('Loss/total', losses['total_loss'], global_step)
                writer.add_scalar('Loss/action', losses['action_loss'], global_step)
                writer.add_scalar('Loss/align', losses['align_loss'], global_step)
                writer.add_scalar('LR', lr, global_step)
            
            # 保存检查点
            if global_step % args.save_interval == 0:
                checkpoint_path = os.path.join(
                    args.checkpoint_dir,
                    f"checkpoint_step_{global_step}.pt"
                )
                torch.save({
                    'global_step': global_step,
                    'vla_state_dict': vla_model.state_dict(),
                    'projector_state_dict': projector.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'args': vars(args),
                }, checkpoint_path)
                logger.info(f"💾 检查点已保存: {checkpoint_path}")
            
            pbar.update(1)
            
        except Exception as e:
            logger.error(f"❌ 训练步骤错误: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    pbar.close()
    
    # ========== 10. 保存最终模型 ==========
    logger.info("\n" + "=" * 80)
    logger.info("✅ 训练完成！")
    logger.info("=" * 80)
    
    final_path = os.path.join(args.checkpoint_dir, "final_model.pt")
    torch.save({
        'vla_state_dict': vla_model.state_dict(),
        'projector_state_dict': projector.state_dict(),
        'args': vars(args),
    }, final_path)
    logger.info(f"💾 最终模型已保存: {final_path}")
    
    writer.close()


if __name__ == "__main__":
    main()


