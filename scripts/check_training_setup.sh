#!/bin/bash
# 训练前检查清单
# 验证所有路径和依赖是否正确配置

echo "=========================================="
echo "🔍 LIBERO 训练前检查清单"
echo "=========================================="

# 颜色定义
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

check_pass=0
check_fail=0

# 检查函数
check_item() {
    if [ $1 -eq 0 ]; then
        echo -e "${GREEN}✓${NC} $2"
        ((check_pass++))
    else
        echo -e "${RED}✗${NC} $2"
        ((check_fail++))
    fi
}

echo ""
echo "1️⃣  检查数据集路径..."
echo "----------------------------------------"

DATA_DIR="/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/libero"
if [ -d "$DATA_DIR" ]; then
    check_item 0 "数据集目录存在: $DATA_DIR"
    
    # 检查 4 个子数据集
    for dataset in "libero_10_no_noops" "libero_goal_no_noops" "libero_object_no_noops" "libero_spatial_no_noops"; do
        if [ -d "$DATA_DIR/$dataset" ]; then
            check_item 0 "  - $dataset"
        else
            check_item 1 "  - $dataset (缺失)"
        fi
    done
else
    check_item 1 "数据集目录不存在: $DATA_DIR"
fi

echo ""
echo "2️⃣  检查模型路径..."
echo "----------------------------------------"

OPENPI_CHECKPOINT="/SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu/checkpoints/pi05_libero_pytorch"
if [ -d "$OPENPI_CHECKPOINT" ]; then
    check_item 0 "OpenPI checkpoint: $OPENPI_CHECKPOINT"
else
    check_item 1 "OpenPI checkpoint 不存在: $OPENPI_CHECKPOINT"
fi

SVD_PATH="/SSD_DISK/users/wangyuang/Ctrl-World/ckpt/svd"
if [ -d "$SVD_PATH" ]; then
    check_item 0 "SVD 模型: $SVD_PATH"
else
    check_item 1 "SVD 模型不存在: $SVD_PATH"
fi

CLIP_PATH="/SSD_DISK/users/wangyuang/Ctrl-World/ckpt/clip"
if [ -d "$CLIP_PATH" ]; then
    check_item 0 "CLIP 模型: $CLIP_PATH"
else
    check_item 1 "CLIP 模型不存在: $CLIP_PATH"
fi

echo ""
echo "3️⃣  检查 Python 依赖..."
echo "----------------------------------------"

# 检查 PyTorch
python -c "import torch" 2>/dev/null
check_item $? "PyTorch"

# 检查 TensorFlow
python -c "import tensorflow" 2>/dev/null
check_item $? "TensorFlow (用于 RLDS 数据加载)"

# 检查 TensorFlow Datasets
python -c "import tensorflow_datasets" 2>/dev/null
check_item $? "TensorFlow Datasets"

# 检查 dlimp
python -c "import dlimp" 2>/dev/null
check_item $? "dlimp (RLDS 数据处理)"

# 检查 diffusers
python -c "import diffusers" 2>/dev/null
check_item $? "diffusers (Ctrl-World VAE)"

# 检查 OpenPI
python -c "import sys; sys.path.insert(0, 'src'); from openpi.training.libero_rlds_dataset import LiberoRldsDataset" 2>/dev/null
check_item $? "OpenPI LIBERO 数据加载器"

echo ""
echo "4️⃣  检查 GPU 可用性..."
echo "----------------------------------------"

# 检查 CUDA
if command -v nvidia-smi &> /dev/null; then
    check_item 0 "nvidia-smi 可用"
    
    # 显示 GPU 信息
    echo ""
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | while read line; do
        echo "  GPU: $line"
    done
    
    # 检查是否有 8 个 GPU
    gpu_count=$(nvidia-smi --query-gpu=count --format=csv,noheader | head -1)
    if [ "$gpu_count" -ge 8 ]; then
        check_item 0 "GPU 数量: $gpu_count (>= 8)"
    else
        check_item 1 "GPU 数量: $gpu_count (需要 >= 8)"
    fi
else
    check_item 1 "nvidia-smi 不可用"
fi

echo ""
echo "5️⃣  检查训练脚本..."
echo "----------------------------------------"

TRAIN_SCRIPT="scripts/train_align_pytorch_svd.py"
if [ -f "$TRAIN_SCRIPT" ]; then
    check_item 0 "训练脚本: $TRAIN_SCRIPT"
else
    check_item 1 "训练脚本不存在: $TRAIN_SCRIPT"
fi

RUN_SCRIPT="scripts/run_train_libero.sh"
if [ -f "$RUN_SCRIPT" ]; then
    check_item 0 "启动脚本: $RUN_SCRIPT"
    if [ -x "$RUN_SCRIPT" ]; then
        check_item 0 "  - 可执行权限"
    else
        check_item 1 "  - 缺少可执行权限 (运行: chmod +x $RUN_SCRIPT)"
    fi
else
    check_item 1 "启动脚本不存在: $RUN_SCRIPT"
fi

TEST_SCRIPT="scripts/test_libero_dataset.py"
if [ -f "$TEST_SCRIPT" ]; then
    check_item 0 "测试脚本: $TEST_SCRIPT"
else
    check_item 1 "测试脚本不存在: $TEST_SCRIPT"
fi

echo ""
echo "6️⃣  检查输出目录..."
echo "----------------------------------------"

OUTPUT_DIR="./checkpoints/openpi_ctrlworld_libero"
if [ -d "$OUTPUT_DIR" ]; then
    check_item 0 "输出目录已存在: $OUTPUT_DIR"
else
    echo -e "${YELLOW}⚠${NC}  输出目录不存在，将在训练时创建: $OUTPUT_DIR"
fi

echo ""
echo "=========================================="
echo "📊 检查结果"
echo "=========================================="
echo -e "通过: ${GREEN}$check_pass${NC}"
echo -e "失败: ${RED}$check_fail${NC}"
echo ""

if [ $check_fail -eq 0 ]; then
    echo -e "${GREEN}✅ 所有检查通过！可以开始训练。${NC}"
    echo ""
    echo "建议的下一步："
    echo "1. 测试数据加载: python scripts/test_libero_dataset.py"
    echo "2. 开始训练: bash scripts/run_train_libero.sh"
    exit 0
else
    echo -e "${RED}❌ 有 $check_fail 项检查失败，请先解决问题。${NC}"
    echo ""
    echo "常见问题解决："
    echo "1. 安装缺失的依赖: pip install tensorflow tensorflow_datasets dlimp"
    echo "2. 检查路径配置是否正确"
    echo "3. 确保有足够的 GPU 资源"
    exit 1
fi

