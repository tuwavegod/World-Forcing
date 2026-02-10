# 🚀 快速开始指南

## 在 LIBERO 数据集上训练 OpenPI + Ctrl-World 对齐模型

### 步骤 1: 检查环境配置

运行检查脚本，确保所有依赖和路径都正确配置：

```bash
cd /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu
bash scripts/check_training_setup.sh
```

如果有任何检查失败，请按照提示解决问题。

### 步骤 2: 安装依赖（如果需要）

如果缺少 RLDS 相关依赖，运行：

```bash
pip install tensorflow tensorflow_datasets dlimp
```

### 步骤 3: 测试数据加载

在开始完整训练前，先测试数据加载是否正常：

```bash
python scripts/test_libero_dataset.py
```

预期输出应该显示：
- 成功加载 4 个 LIBERO 数据集
- 显示 batch 的维度信息
- 显示示例语言指令
- 没有错误信息

### 步骤 4: 开始训练

#### 方法 A: 使用预配置的启动脚本（推荐）

```bash
bash scripts/run_train_libero.sh
```

#### 方法 B: 自定义参数

```bash
torchrun \
    --nproc_per_node=8 \
    --master_port=29500 \
    scripts/train_align_pytorch_svd.py \
    --data_dir /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/libero \
    --output_dir ./checkpoints/openpi_ctrlworld_libero \
    --openpi_checkpoint /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero_pytorch \
    --svd_path /SSD_DISK/users/wangyuang/Ctrl-World/ckpt/svd \
    --batch_size 4 \
    --num_steps 10000 \
    --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 \
    --align_coeff 0.5 \
    --save_steps 500 \
    --log_steps 10
```

### 步骤 5: 监控训练

训练日志会实时显示：

```
2026-02-10 10:00:00 [INFO] 🚀 OpenPI + Ctrl-World 对齐训练 (LIBERO RLDS)
2026-02-10 10:00:05 [INFO] ✓ OpenPI 加载完成 (1.15B 参数)
2026-02-10 10:00:10 [INFO] ✓ VAE 加载完成
2026-02-10 10:00:15 [INFO] ✓ LIBERO 数据集创建完成
2026-02-10 10:00:20 [INFO] 🎯 开始训练...
2026-02-10 10:01:00 [INFO] Step 10/10000: loss=0.1234, align_loss=0.2468
2026-02-10 10:02:00 [INFO] Step 20/10000: loss=0.1156, align_loss=0.2312
...
2026-02-10 10:10:00 [INFO] 💾 保存检查点: ./checkpoints/openpi_ctrlworld_libero/checkpoint-500.pt
```

### 步骤 6: 检查输出

训练完成后，检查点保存在：

```bash
ls -lh checkpoints/openpi_ctrlworld_libero/
```

你应该看到：
- `checkpoint-500.pt`
- `checkpoint-1000.pt`
- ...
- `checkpoint-10000.pt`
- `final_model.pt`

## 训练配置说明

### 默认配置（8x A6000 GPUs）

| 参数 | 值 | 说明 |
|------|-----|------|
| GPUs | 8 | 使用 DDP 数据并行 |
| Batch size per GPU | 4 | 每个 GPU 的 batch size |
| Gradient accumulation | 8 | 梯度累积步数 |
| Effective batch size | 256 | 4 × 8 × 8 = 256 |
| Learning rate | 1e-4 | Adam 学习率 |
| Total steps | 10,000 | 总训练步数 |
| Save interval | 500 | 每 500 步保存一次 |
| Log interval | 10 | 每 10 步记录一次 |

### 内存使用（每个 GPU）

| 组件 | 内存 | 状态 |
|------|------|------|
| Ctrl-World VAE | ~2-3 GB | Frozen (FP32) |
| OpenPI | ~15-25 GB | Training (BF16) |
| Projector | ~0.5 GB | Training (BF16) |
| 激活值 + 梯度 | ~5-10 GB | - |
| **总计** | **~20-28 GB** | **/ 48 GB** |

## 常见问题

### Q1: 如何减少内存使用？

**方法 1**: 减小 batch size
```bash
--batch_size 2 --gradient_accumulation_steps 16
```

**方法 2**: 使用更少的 GPU
```bash
torchrun --nproc_per_node=4 scripts/train_align_pytorch_svd.py ...
```

### Q2: 如何加速训练？

**方法 1**: 增加 batch size（如果内存允许）
```bash
--batch_size 8 --gradient_accumulation_steps 4
```

**方法 2**: 减少保存频率
```bash
--save_steps 1000
```

### Q3: 训练中断后如何恢复？

目前脚本不支持自动恢复，但你可以：
1. 找到最新的检查点（如 `checkpoint-5000.pt`）
2. 修改脚本加载检查点
3. 调整 `--num_steps` 继续训练

### Q4: 如何验证训练效果？

训练完成后，可以：
1. 查看损失曲线是否下降
2. 使用 `scripts/eval_libero.py` 评估模型
3. 在 LIBERO 仿真环境中测试策略

## 预期训练时间

- **每步时间**: 约 1-2 秒
- **10,000 步**: 约 3-6 小时
- **瓶颈**: VAE 编码和数据 I/O

## 下一步

训练完成后：

1. **评估模型**:
   ```bash
   python scripts/eval_libero.py --checkpoint checkpoints/openpi_ctrlworld_libero/final_model.pt
   ```

2. **可视化结果**: 分析对齐损失和动作预测精度

3. **微调优化**: 根据评估结果调整超参数

4. **部署测试**: 在 LIBERO 仿真环境中测试策略

## 获取帮助

如果遇到问题：

1. 查看 `scripts/README_LIBERO_TRAINING.md` 详细文档
2. 查看 `LIBERO_INTEGRATION_SUMMARY.md` 技术细节
3. 检查训练日志中的错误信息
4. 运行 `bash scripts/check_training_setup.sh` 诊断配置问题

---

**准备好了吗？开始训练吧！** 🚀

```bash
cd /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu
bash scripts/check_training_setup.sh  # 先检查
bash scripts/run_train_libero.sh      # 开始训练
```

