"""
Evaluation script for OpenPI + Ctrl-World SVD alignment on Libero.

Usage:
  python scripts/eval_libero.py --checkpoint path/to/checkpoint.pt --gpu 0
"""

import sys
import os
import argparse

# Add src/ directory to Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
src_dir = os.path.join(project_root, 'src')
sys.path.insert(0, src_dir)

# Add Ctrl-World to path
ctrl_world_path = '/SSD_DISK/users/wangyuang/Ctrl-World'
sys.path.append(ctrl_world_path)

import logging
import torch
import numpy as np
from tqdm import tqdm

import openpi.training.config as _config
from openpi.models_pytorch import pi0_align_pytorch_svd, projectors
from openpi.data.libero_dataset import create_libero_dataloader


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate OpenPI + Ctrl-World on Libero')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--data-root', type=str, default='/SSD_DISK/users/wangyuang/libero_data',
                       help='Path to Libero data')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val'],
                       help='Dataset split to evaluate')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Setup device
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")
    
    # Load checkpoint
    logging.info(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    
    # Create model (need to get config from somewhere - for now use default)
    # TODO: Save config with checkpoint
    from openpi.models import pi0 as _pi0_config
    model_config = _pi0_config.PI0Config()
    
    # Create a minimal extra_config
    class ExtraConfig:
        align_loss_coeff = 0.5
        openpi_layers_align = [12]
        ctrl_world_num_frames = 5
        svd_latent_size = (192, 320)
    
    extra_config = ExtraConfig()
    
    # Build model
    logging.info("Building model...")
    model = pi0_align_pytorch_svd.PI0PytorchSVD(model_config, extra_config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Create data loader
    logging.info("Creating data loader...")
    val_loader = create_libero_dataloader(
        data_root=args.data_root,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=4,
        history_len=6,
        future_len=5,
        action_horizon=10,
        shuffle=False,
    )
    
    # Evaluate
    logging.info("Starting evaluation...")
    metrics = evaluate(model, val_loader, device)
    
    # Print results
    logging.info("=" * 50)
    logging.info("Evaluation Results:")
    logging.info("=" * 50)
    for key, value in metrics.items():
        logging.info(f"{key}: {value:.4f}")
    logging.info("=" * 50)


def evaluate(model, dataloader, device):
    """
    Evaluate model on dataset.
    
    Returns:
        metrics: Dict of evaluation metrics
    """
    model.eval()
    
    total_action_loss = 0.0
    total_samples = 0
    
    action_errors = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move batch to device
            batch = move_batch_to_device(batch, device)
            
            # Forward pass (without Ctrl-World components for faster eval)
            _, loss_dict = model(batch)
            
            total_action_loss += loss_dict['action_loss'] * batch['actions'].shape[0]
            total_samples += batch['actions'].shape[0]
            
            # Compute action prediction error
            # TODO: Implement proper action sampling
            # For now, just use random predictions as placeholder
            pred_actions = model.sample_actions(batch)
            gt_actions = batch['actions']
            
            error = torch.mean((pred_actions - gt_actions) ** 2, dim=(1, 2))
            action_errors.extend(error.cpu().numpy().tolist())
    
    metrics = {
        'action_loss': total_action_loss / total_samples,
        'action_mse': np.mean(action_errors),
        'action_mse_std': np.std(action_errors),
    }
    
    return metrics


def move_batch_to_device(batch, device):
    """Move batch tensors to device."""
    new_batch = {}
    for key, value in batch.items():
        if isinstance(value, dict):
            new_batch[key] = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                             for k, v in value.items()}
        elif isinstance(value, torch.Tensor):
            new_batch[key] = value.to(device)
        else:
            new_batch[key] = value
    return new_batch


if __name__ == "__main__":
    main()
