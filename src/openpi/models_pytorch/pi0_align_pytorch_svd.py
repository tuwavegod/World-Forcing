"""
PI0 model with Ctrl-World SVD alignment for PyTorch.
Simplified version for alignment training.
"""

import logging
import torch
from torch import nn
import torch.nn.functional as F

import openpi.models.gemma as _gemma
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel


class Pi0AlignPyTorchSVD(nn.Module):
    """Simplified PI0 model for Ctrl-World alignment training."""
    
    def __init__(
        self,
        pretrained_path=None,
        history_len=1,
        pred_horizon=8,
        action_dim=7,
        use_float32=True
    ):
        super().__init__()
        
        # 保存配置
        self.history_len = history_len
        self.pred_horizon = pred_horizon
        self.action_dim = action_dim
        self.use_float32 = use_float32
        
        # 创建简化的配置
        class SimpleConfig:
            def __init__(self):
                self.paligemma_variant = "gemma_2b"  # 使用有效的变体
                self.action_expert_variant = "gemma_300m"
                self.pi05 = False
                self.action_horizon = pred_horizon
                self.action_dim = action_dim
                self.history_len = history_len
        
        self.config = SimpleConfig()
        
        # 获取配置
        paligemma_config = _gemma.get_config(self.config.paligemma_variant)
        action_expert_config = _gemma.get_config(self.config.action_expert_variant)

        # 创建 PaliGemma + Expert 模型
        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True]
        )
        
        # 加载预训练权重（如果提供）
        if pretrained_path:
            self._load_pretrained_weights(pretrained_path)
        
        # 设置精度
        if use_float32:
            self.float()
        
        logging.info(f"✓ Pi0AlignPyTorchSVD initialized")
    
    def _load_pretrained_weights(self, pretrained_path):
        """加载预训练权重"""
        try:
            import os
            if not os.path.exists(pretrained_path):
                logging.warning(f"❌ Pretrained path does not exist: {pretrained_path}")
                logging.warning("⚠️  Using random initialization (training from scratch)")
                return
            
            # 检查是否是 PyTorch 格式 (.safetensors 或 .pt)
            safetensors_path = os.path.join(pretrained_path, "model.safetensors")
            pt_path = os.path.join(pretrained_path, "pytorch_model.bin")
            
            if os.path.exists(safetensors_path):
                logging.info(f"✓ Found PyTorch checkpoint: {safetensors_path}")
                from safetensors.torch import load_file
                state_dict = load_file(safetensors_path)
                self.load_state_dict(state_dict, strict=False)
                logging.info("✓ Successfully loaded pretrained weights from safetensors")
                return
            elif os.path.exists(pt_path):
                logging.info(f"✓ Found PyTorch checkpoint: {pt_path}")
                state_dict = torch.load(pt_path, map_location='cpu')
                self.load_state_dict(state_dict, strict=False)
                logging.info("✓ Successfully loaded pretrained weights from .pt file")
                return
            
            # 检查是否是 JAX/Orbax 格式
            params_dir = os.path.join(pretrained_path, "params")
            if os.path.exists(params_dir):
                logging.warning("=" * 80)
                logging.warning("⚠️  Found JAX/Orbax checkpoint format")
                logging.warning("⚠️  This format needs to be converted to PyTorch first!")
                logging.warning("")
                logging.warning("📝 To convert, run:")
                logging.warning(f"   cd /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu")
                logging.warning(f"   python examples/convert_jax_model_to_pytorch.py \\")
                logging.warning(f"       --checkpoint_dir {pretrained_path} \\")
                logging.warning(f"       --config_name pi0_libero \\")
                logging.warning(f"       --output_path {pretrained_path}_pytorch")
                logging.warning("")
                logging.warning("⚠️  For now, using random initialization (training from scratch)")
                logging.warning("=" * 80)
                return
            
            logging.warning(f"❌ No recognized checkpoint format found in {pretrained_path}")
            logging.warning("⚠️  Using random initialization (training from scratch)")
            
        except Exception as e:
            logging.error(f"❌ Failed to load pretrained weights: {e}")
            logging.warning("⚠️  Using random initialization (training from scratch)")
            import traceback
            traceback.print_exc()
    
    def _get_openpi_hidden_states(self, images):
        """
        提取 OpenPI 的中间特征
        
        Args:
            images: dict with 'primary' key, shape (B, C, H, W)
            
        Returns:
            vision_features: BaseModelOutputWithPooling
        """
        # 获取当前图像
        if isinstance(images, dict):
            if 'primary' in images:
                current_images = images['primary']
            else:
                current_images = list(images.values())[0]
        else:
            current_images = images
        
        # 如果是序列，取最后一帧
        if current_images.ndim == 5:  # (B, T, C, H, W)
            current_images = current_images[:, -1]
        
        # 通过 vision encoder 提取特征
        vision_features = self.paligemma_with_expert.paligemma.vision_tower(current_images)
        
        return vision_features
    
    def forward(self, observation, instruction="", return_features=False):
        """前向传播"""
        vision_features = self._get_openpi_hidden_states(observation)
        
        if return_features:
            return None, vision_features
        
        return None

    def sample_actions(self, observation, instruction="", rng_key=None):
        """采样动作（推理用）"""
        batch_size = 1
        actions = torch.zeros(batch_size, self.pred_horizon, self.action_dim)
        return actions


# 别名
class Pi0PytorchSVD(Pi0AlignPyTorchSVD):
    """Alias for backward compatibility"""
    pass
