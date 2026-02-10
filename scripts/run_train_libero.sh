#!/bin/bash
# 在 LIBERO RLDS 数据集上训练 OpenPI + Ctrl-World 对齐模型
# 使用 8x A6000 GPUs (DDP)

# 设置路径
DATA_DIR="/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/libero"
OUTPUT_DIR="./checkpoints/openpi_ctrlworld_libero"
OPENPI_CHECKPOINT="/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero_pytorch"
SVD_PATH="/SSD_DISK/users/wangyuang/Ctrl-World/ckpt/svd"
CLIP_PATH="/SSD_DISK/users/wangyuang/Ctrl-World/ckpt/clip"
CTRL_WORLD_CHECKPOINT="/SSD_DISK/users/wangyuang/Ctrl-World/ckpt/ctrl_world/checkpoint-159000.pt"

# 训练超参数
BATCH_SIZE=1  # 每个 GPU 的 batch size
NUM_STEPS=10000  # 总训练步数
GRADIENT_ACCUMULATION_STEPS=8  # 梯度累积步数
LEARNING_RATE=1e-4
ALIGN_COEFF=0.5

# 日志与保存
SAVE_STEPS=1000
LOG_STEPS=10

# 模型参数
HISTORY_LEN=5
PRED_HORIZON=6

# 使用 torchrun 启动 8-GPU DDP 训练
torchrun \
    --nproc_per_node=8 \
    scripts/train_align_pytorch_svd.py \
    --data_dir ${DATA_DIR} \
    --output_dir ${OUTPUT_DIR} \
    --openpi_checkpoint ${OPENPI_CHECKPOINT} \
    --ctrl_world_checkpoint ${CTRL_WORLD_CHECKPOINT} \
    --svd_path ${SVD_PATH} \
    --clip_path ${CLIP_PATH} \
    --batch_size ${BATCH_SIZE} \
    --num_steps ${NUM_STEPS} \
    --gradient_accumulation_steps ${GRADIENT_ACCUMULATION_STEPS} \
    --learning_rate ${LEARNING_RATE} \
    --align_coeff ${ALIGN_COEFF} \
    --save_steps ${SAVE_STEPS} \
    --log_steps ${LOG_STEPS} \
    --history_len ${HISTORY_LEN} \
    --pred_horizon ${PRED_HORIZON}

