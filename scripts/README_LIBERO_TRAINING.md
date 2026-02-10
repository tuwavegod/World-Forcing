# OpenPI + Ctrl-World 在 LIBERO 数据集上的对齐训练

## 概述

本训练脚本实现了在 LIBERO RLDS 数据集上训练 OpenPI 模型，使用 Ctrl-World 的 VAE latents 作为监督信号进行特征对齐。

## 数据集

使用 4 个 LIBERO RLDS 数据集：
- `libero_10_no_noops`
- `libero_goal_no_noops`
- `libero_object_no_noops`
- `libero_spatial_no_noops`

数据集位置：`/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/libero`

## 依赖安装

训练脚本需要以下额外依赖（用于 RLDS 数据加载）：

```bash
pip install tensorflow tensorflow_datasets dlimp
```

## 训练配置

### 硬件配置
- **GPU**: 8x NVIDIA A6000 (48GB each)
- **训练方式**: DDP (DistributedDataParallel)
- **每个 GPU 内存使用**: 约 20-28GB
  - Ctrl-World VAE (frozen): ~2-3GB
  - OpenPI (training): ~15-25GB
  - Projector (training): ~0.5GB

### 训练超参数
- **Batch size per GPU**: 4
- **Gradient accumulation steps**: 8
- **Effective batch size**: 4 × 8 × 8 = 256
- **Learning rate**: 1e-4
- **Alignment loss coefficient**: 0.5
- **Total training steps**: 10,000
- **Save checkpoint every**: 500 steps
- **Log every**: 10 steps

### 模型参数
- **History length**: 1 (使用当前帧)
- **Prediction horizon**: 8 (预测未来 8 步动作)
- **Action dimension**: 7 (6 joint positions + 1 gripper)

## 使用方法

### 方法 1: 使用启动脚本（推荐）

```bash
cd /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu
bash scripts/run_train_libero.sh
```

### 方法 2: 手动启动

```bash
torchrun \
    --nproc_per_node=8 \
    scripts/train_align_pytorch_svd.py \
    --data_dir /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/libero \
    --output_dir ./checkpoints/openpi_ctrlworld_libero \
    --openpi_checkpoint /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero_pytorch \
    --svd_path /SSD_DISK/users/wangyuang/Ctrl-World/ckpt/svd \
    --batch_size 1 \
    --num_steps 10000 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --align_coeff 0.5
```

## 训练流程

1. **数据加载**: 
   - 从 RLDS 格式加载 LIBERO 数据集
   - 自动解码图像、提取动作和语言指令
   - 使用 shuffle buffer (50k) 进行数据混洗

2. **特征提取**:
   - 使用 Ctrl-World VAE 编码图像为 latents (frozen)
   - 使用 OpenPI 提取视觉特征 (trainable)

3. **对齐训练**:
   - 通过 AlignmentProjector 将 OpenPI 特征投影到 VAE latent 空间
   - 计算 MSE 对齐损失
   - 联合训练 OpenPI 和 Projector

4. **检查点保存**:
   - 每 500 步保存一次检查点
   - 包含 OpenPI、Projector 和 Optimizer 状态

## 输出

训练完成后，检查点将保存在：
```
./checkpoints/openpi_ctrlworld_libero/
├── checkpoint-500.pt
├── checkpoint-1000.pt
├── ...
├── checkpoint-10000.pt
└── final_model.pt
```

每个检查点包含：
- `openpi_state_dict`: OpenPI 模型权重
- `projector_state_dict`: 对齐投影器权重
- `optimizer_state_dict`: 优化器状态
- `global_step`: 当前训练步数

## 监控训练

训练日志会显示：
- 每 10 步的损失值
- 对齐损失 (align_loss)
- 总损失 (loss)
- 检查点保存信息

示例输出：
```
2026-02-10 10:00:00 [INFO] Step 10/10000: loss=0.1234, align_loss=0.2468
2026-02-10 10:01:00 [INFO] Step 20/10000: loss=0.1156, align_loss=0.2312
...
2026-02-10 10:05:00 [INFO] 💾 保存检查点: ./checkpoints/openpi_ctrlworld_libero/checkpoint-500.pt
```

## 注意事项

1. **内存管理**: 
   - VAE 使用 FP32 精度（更稳定的编码）
   - OpenPI 和 Projector 使用 BF16 精度（节省内存）
   - 如果遇到 OOM，可以减小 batch_size 或增加 gradient_accumulation_steps

2. **数据格式**:
   - LIBERO 数据集只提供当前帧，没有历史帧序列
   - 训练时使用当前帧作为 history
   - Future 帧用当前帧重复填充（主要用于 VAE 编码）

3. **分布式训练**:
   - 使用 PyTorch DDP 进行数据并行
   - 每个 GPU 加载完整模型
   - RLDS 数据集会自动 repeat，确保无限数据流

4. **Ctrl-World 集成**:
   - 当前使用 SVD 的 VAE（如果提供 --svd_path）
   - VAE 权重冻结，仅用于特征提取
   - 未来可以加载完整的 Ctrl-World checkpoint

## 故障排除

### 问题 1: ModuleNotFoundError: No module named 'tensorflow_datasets'
**解决方案**: 安装 RLDS 依赖
```bash
pip install tensorflow tensorflow_datasets dlimp
```

### 问题 2: CUDA Out of Memory
**解决方案**: 减小 batch size 或增加梯度累积
```bash
--batch_size 2 --gradient_accumulation_steps 16
```

### 问题 3: 数据集加载失败
**解决方案**: 检查数据集路径和版本
```bash
ls -la /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/libero/
# 应该看到 4 个数据集目录
```

## 下一步

训练完成后，可以：
1. 使用 `scripts/eval_libero.py` 评估模型性能
2. 在 LIBERO 仿真环境中测试策略
3. 微调模型以提升特定任务性能

