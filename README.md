# OpenPI-SF-Simu: OpenPI + Ctrl-World SVD Alignment for Libero

将 Ctrl-World 世界模型与 OpenPI 视觉-语言-动作（VLA）模型结合，通过 SVD 对齐提升机器人策略学习性能。

## 🎯 项目概述

本项目实现了一个创新的机器人学习框架，结合了：

- **OpenPI**: 基于 PaliGemma 的视觉-语言-动作（VLA）模型
- **Ctrl-World**: 基于 Stable Video Diffusion (SVD) 的世界模型
- **SVD Alignment**: 通过对齐机制将世界模型的预测与 VLA 的中间层特征结合

### 核心思想

1. **世界模型预测**: Ctrl-World 使用 SVD 预测未来视频帧的 latent 表示
2. **VLA 动作预测**: OpenPI 基于当前观察预测机器人动作序列
3. **特征对齐**: 通过 projector 将 Ctrl-World 的 pred_latents 与 OpenPI 中间层特征对齐
4. **联合训练**: 使用 action loss + alignment loss 共同优化整个 VLA 模型

## 📁 项目结构

```
openpi-SF-simu/
├── src/
│   └── openpi/
│       ├── data/
│       │   └── libero_dataset.py          # Libero 数据加载器
│       └── models_pytorch/
│           ├── pi0_align_pytorch_svd.py   # OpenPI + SVD 对齐模型
│           └── projectors.py              # SVD 对齐 projector
├── scripts/
│   ├── train_align_pytorch_svd.py         # 训练脚本
│   ├── eval_libero.py                     # 评估脚本
│   ├── run_distributed_train.sh           # 分布式训练启动脚本
│   ├── run_single_gpu_train.sh            # 单 GPU 训练脚本
│   └── config.py                          # Ctrl-World 配置
├── outputs/                               # 训练输出（checkpoints, logs）
├── TRAINING_GUIDE.md                      # 详细训练指南
└── README.md                              # 本文件
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 激活 conda 环境
source /SSD_DISK/users/wangyuang/anaconda/etc/profile.d/conda.sh
conda activate spatialforcing

# 验证环境
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import diffusers; print(f'Diffusers: {diffusers.__version__}')"
```

### 2. 数据准备

确保 Libero 数据集位于正确路径：

```bash
ls /SSD_DISK/users/wangyuang/libero_data/train/
ls /SSD_DISK/users/wangyuang/libero_data/val/
```

### 3. 启动训练

#### 分布式训练（推荐）

```bash
cd /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu

# 使用 4 个 GPU
bash scripts/run_distributed_train.sh 4

# 使用 8 个 GPU
bash scripts/run_distributed_train.sh 8
```

#### 单 GPU 训练

```bash
# 使用 GPU 0
bash scripts/run_single_gpu_train.sh 0
```

### 4. 监控训练

```bash
# 启动 TensorBoard
tensorboard --logdir outputs/openpi_svd_align_libero/tensorboard --port 6006

# 监控 GPU 使用
watch -n 1 nvidia-smi
```

### 5. 评估模型

```bash
python scripts/eval_libero.py \
    --checkpoint outputs/openpi_svd_align_libero/best_model.pt \
    --data-root /SSD_DISK/users/wangyuang/libero_data \
    --gpu 0
```

## 📊 训练配置

### 默认超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| Batch Size (per GPU) | 4 | 每个 GPU 的批次大小 |
| Learning Rate | 5e-5 | 学习率 |
| Num Epochs | 50 | 训练轮数 |
| Save Interval | 1000 | Checkpoint 保存间隔（步数）|
| Align Loss Coeff | 0.5 | SVD 对齐损失系数 |
| History Frames | 6 | 历史帧数 |
| Future Frames | 5 | 预测未来帧数 |
| Action Horizon | 10 | 动作预测长度 |

### 修改配置

编辑 `scripts/run_distributed_train.sh` 或 `scripts/run_single_gpu_train.sh` 中的变量。

## 🔧 技术细节

### 模型架构

```
Input: Images (B, T, C, H, W) + Instructions
  │
  ├─> OpenPI (VLA)
  │   ├─> PaliGemma Vision Encoder
  │   ├─> Language Model
  │   └─> Action Expert → Predicted Actions
  │
  └─> Ctrl-World (World Model)
      ├─> VAE Encoder → Latents
      ├─> SVD UNet → Predicted Future Latents
      └─> Projector → Aligned Features
          │
          └─> Alignment Loss with OpenPI Hidden States
```

### 损失函数

```
Total Loss = Action Loss + α × SVD Alignment Loss

其中：
- Action Loss: MSE(predicted_actions, ground_truth_actions)
- SVD Alignment Loss: Cosine similarity between:
  * Ctrl-World predicted latents (projected)
  * OpenPI intermediate layer features
- α: Alignment loss coefficient (default: 0.5)
```

### 数据流

1. **输入**: 图像序列 (history + future) + 动作序列 + 语言指令
2. **VAE 编码**: 将图像编码为 latents
3. **Ctrl-World 预测**: 基于 history latents 和 actions 预测 future latents
4. **OpenPI 处理**: 基于当前图像和指令预测动作
5. **特征对齐**: 将 Ctrl-World 的 pred_latents 与 OpenPI 中间层特征对齐
6. **损失计算**: Action loss + Alignment loss
7. **反向传播**: 只更新 OpenPI 和 Projector 参数（Ctrl-World 和 VAE 冻结）

## 📈 性能优化

### 显存优化

- ✅ 梯度检查点（Gradient Checkpointing）
- ✅ 冻结 Ctrl-World 和 VAE
- ✅ 混合精度训练（FP16）
- 💡 减小 batch size
- 💡 降低图像分辨率

### 训练速度优化

- ✅ 分布式数据并行（DDP）
- ✅ Pin memory
- ✅ 多进程数据加载
- 💡 梯度累积
- 💡 使用更快的数据格式

## 🐛 故障排除

### CUDA Out of Memory

```bash
# 减小 batch size
BATCH_SIZE=2 bash scripts/run_distributed_train.sh 4

# 使用更少的 GPU
bash scripts/run_distributed_train.sh 2
```

### 数据加载错误

```bash
# 检查数据路径
ls /SSD_DISK/users/wangyuang/libero_data/train/

# 验证 HDF5 文件
python -c "import h5py; f = h5py.File('path/to/demo.hdf5', 'r'); print(list(f.keys()))"
```

### 分布式训练挂起

```bash
# 使用 NCCL 调试模式
NCCL_DEBUG=INFO bash scripts/run_distributed_train.sh 4

# 检查 GPU 可用性
nvidia-smi
```

更多故障排除信息，请参考 [TRAINING_GUIDE.md](TRAINING_GUIDE.md)。

## 📚 文档

- [TRAINING_GUIDE.md](TRAINING_GUIDE.md) - 详细的训练指南
- [scripts/config.py](scripts/config.py) - Ctrl-World 配置说明
- [src/openpi/data/libero_dataset.py](src/openpi/data/libero_dataset.py) - 数据加载器文档

## 🔗 相关项目

- [OpenPI](https://github.com/physical-intelligence/pi0) - Physical Intelligence 的开源 VLA 模型
- [Ctrl-World](https://github.com/your-repo/Ctrl-World) - 基于 SVD 的世界模型
- [Libero](https://github.com/Lifelong-Robot-Learning/LIBERO) - 机器人学习基准测试

## 📝 引用

如果本项目对你的研究有帮助，请引用：

```bibtex
@article{openpi2024,
  title={OpenPI: Open-source Physical Intelligence},
  author={Physical Intelligence Team},
  year={2024}
}

@article{ctrlworld2024,
  title={Ctrl-World: World Model with Action Conditioning},
  author={Your Team},
  year={2024}
}
```

## 📄 许可证

本项目遵循 MIT 许可证。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系

如有问题，请通过以下方式联系：

- 提交 GitHub Issue
- 邮件：your.email@example.com

---

**注意**: 本项目仍在积极开发中，部分功能可能需要进一步完善。
