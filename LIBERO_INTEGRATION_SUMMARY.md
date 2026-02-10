# LIBERO RLDS 数据集集成总结

## 完成的工作

### 1. 创建 LIBERO RLDS 数据加载器
**文件**: `src/openpi/training/libero_rlds_dataset.py`

基于 OpenPI 的 `droid_rlds_dataset.py` 改编，支持加载 4 个 LIBERO 数据集：
- `libero_10_no_noops`
- `libero_goal_no_noops`
- `libero_object_no_noops`
- `libero_spatial_no_noops`

**主要特性**:
- 使用 `dlimp` 和 `tensorflow_datasets` 加载 RLDS 格式数据
- 自动解码图像（RLDS 存储的是编码图像）
- 支持 action chunking（将轨迹切分为动作块）
- 支持数据混洗（shuffle buffer）
- 无限循环迭代（自动 repeat）

### 2. 修改训练脚本
**文件**: `scripts/train_align_pytorch_svd.py`

**主要修改**:
1. **导入 LIBERO 数据集**: 添加 `from openpi.training.libero_rlds_dataset import LiberoRldsDataset`

2. **创建数据包装器**: `LiberoDatasetWrapper` 类
   - 将 RLDS 数据格式转换为训练所需格式
   - 处理图像维度转换: `(B, H, W, C)` → `(B, C, H, W)`
   - 归一化图像: `uint8 [0, 255]` → `float32 [0, 1]`
   - 解码文本指令（bytes → string）
   - 构造 history 和 future 图像序列

3. **修改训练循环**:
   - 从基于 epoch 的训练改为基于 steps 的训练（适配无限数据流）
   - 直接迭代 RLDS 数据集（不使用 PyTorch DataLoader）
   - 改进日志输出，显示进度和损失

4. **参数调整**:
   - `--data_dir` 改为必需参数
   - 默认 `batch_size=4`（适合 A6000 48GB）
   - 默认 `gradient_accumulation_steps=8`
   - 有效 batch size = 4 × 8 × 8 GPUs = 256

### 3. 创建启动脚本
**文件**: `scripts/run_train_libero.sh`

一键启动 8-GPU DDP 训练的 bash 脚本：
- 预配置所有路径和超参数
- 使用 `torchrun` 启动分布式训练
- 支持自定义参数覆盖

### 4. 创建测试脚本
**文件**: `scripts/test_libero_dataset.py`

用于验证数据加载的测试脚本：
- 测试 RLDS 数据集是否能正常加载
- 检查数据维度和格式
- 显示示例数据和统计信息
- 验证 4 个数据集是否都能访问

### 5. 创建文档
**文件**: `scripts/README_LIBERO_TRAINING.md`

详细的使用文档，包含：
- 训练配置说明
- 硬件要求和内存使用
- 使用方法和命令示例
- 训练流程说明
- 故障排除指南

## 数据流程

```
LIBERO RLDS 数据集
    ↓
LiberoRldsDataset (加载 + 预处理)
    ↓
LiberoDatasetWrapper (格式转换)
    ↓
训练循环
    ├─ 图像 → VAE → latents (Ctrl-World)
    ├─ 图像 → OpenPI → features
    └─ AlignmentProjector → 对齐损失
```

## 关键设计决策

### 1. 为什么不使用 PyTorch DataLoader？
- RLDS 数据集已经在内部处理了 batching 和 shuffling
- RLDS 使用 TensorFlow 的数据管道，与 PyTorch DataLoader 不兼容
- 直接迭代 RLDS 数据集更简单高效

### 2. 为什么使用无限数据流？
- RLDS 数据集自动 repeat，提供无限数据
- 避免了 epoch 边界的复杂性
- 更适合大规模训练（类似 DROID 的做法）

### 3. 如何处理缺失的历史帧？
- LIBERO 数据集只提供当前帧（不像视频数据集有帧序列）
- 使用当前帧作为 history（`history_len=1`）
- Future 帧用当前帧重复填充（主要用于 VAE 编码维度匹配）

### 4. 为什么 VAE 使用 FP32？
- VAE 编码需要更高精度以保持特征质量
- VAE 是冻结的，计算量相对较小
- OpenPI 和 Projector 使用 BF16 节省内存

## 依赖要求

训练需要安装以下额外依赖：

```bash
pip install tensorflow tensorflow_datasets dlimp
```

**注意**: TensorFlow 仅用于数据加载，不会占用 GPU（已配置为 CPU-only）

## 使用示例

### 测试数据加载
```bash
cd /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu
python scripts/test_libero_dataset.py
```

### 启动训练
```bash
cd /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu
bash scripts/run_train_libero.sh
```

### 自定义训练参数
```bash
torchrun --nproc_per_node=8 scripts/train_align_pytorch_svd.py \
    --data_dir /path/to/libero \
    --batch_size 2 \
    --num_steps 20000 \
    --learning_rate 5e-5
```

## 预期性能

### 训练速度
- **每步时间**: 约 1-2 秒（取决于 I/O）
- **10,000 步**: 约 3-6 小时
- **瓶颈**: 主要是 VAE 编码和数据加载

### 内存使用（每个 GPU）
- **Ctrl-World VAE (frozen)**: ~2-3 GB
- **OpenPI (training)**: ~15-25 GB
- **Projector (training)**: ~0.5 GB
- **激活值 + 梯度**: ~5-10 GB
- **总计**: ~20-28 GB / 48 GB

### 优化建议
1. **减少内存**: 降低 `batch_size` 或增加 `gradient_accumulation_steps`
2. **加速训练**: 增加 `shuffle_buffer_size` 以提高数据混洗质量
3. **提高精度**: 使用更大的 `batch_size` 和更长的训练时间

## 下一步工作

1. **运行测试**: 先运行 `test_libero_dataset.py` 确保数据加载正常
2. **小规模测试**: 用少量步数（如 100 步）测试训练流程
3. **完整训练**: 运行完整的 10,000 步训练
4. **评估模型**: 使用 `eval_libero.py` 评估训练效果
5. **调优**: 根据结果调整超参数

## 文件清单

```
Spatial-Forcing/openpi-SF-simu/
├── src/openpi/training/
│   └── libero_rlds_dataset.py          # LIBERO RLDS 数据加载器
├── scripts/
│   ├── train_align_pytorch_svd.py      # 训练脚本（已修改）
│   ├── run_train_libero.sh             # 启动脚本
│   ├── test_libero_dataset.py          # 测试脚本
│   └── README_LIBERO_TRAINING.md       # 使用文档
└── libero/                              # LIBERO 数据集目录
    ├── libero_10_no_noops/
    ├── libero_goal_no_noops/
    ├── libero_object_no_noops/
    └── libero_spatial_no_noops/
```

## 总结

✅ **已完成**:
- LIBERO RLDS 数据加载器实现
- 训练脚本适配 LIBERO 数据集
- 8-GPU DDP 训练支持
- 测试和文档

🎯 **可以开始训练**:
```bash
cd /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu
bash scripts/run_train_libero.sh
```

