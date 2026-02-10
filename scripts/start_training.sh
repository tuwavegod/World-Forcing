#!/bin/bash
# 最终验证和启动脚本

echo "=========================================="
echo "🎯 LIBERO 训练 - 最终验证和启动"
echo "=========================================="
echo ""

# 进入项目目录
cd /SSD_DISK/users/wangyuang/Spatial-Forcing/openpi-SF-simu

echo "📍 当前目录: $(pwd)"
echo ""

# 步骤 1: 环境检查
echo "步骤 1/3: 环境检查"
echo "----------------------------------------"
bash scripts/check_training_setup.sh
CHECK_STATUS=$?

if [ $CHECK_STATUS -ne 0 ]; then
    echo ""
    echo "❌ 环境检查失败，请先解决问题后再继续。"
    echo ""
    echo "常见解决方案："
    echo "1. 安装依赖: pip install tensorflow tensorflow_datasets dlimp"
    echo "2. 检查数据集路径是否正确"
    echo "3. 确保有足够的 GPU 资源"
    exit 1
fi

echo ""
echo "步骤 2/3: 数据加载测试"
echo "----------------------------------------"
read -p "是否运行数据加载测试？(y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python scripts/test_libero_dataset.py
    TEST_STATUS=$?
    
    if [ $TEST_STATUS -ne 0 ]; then
        echo ""
        echo "❌ 数据加载测试失败，请检查错误信息。"
        exit 1
    fi
    echo ""
    echo "✅ 数据加载测试通过！"
fi

echo ""
echo "步骤 3/3: 开始训练"
echo "----------------------------------------"
echo "训练配置："
echo "  - 数据集: 4 个 LIBERO 数据集"
echo "  - GPUs: 8x A6000"
echo "  - Batch size: 4 per GPU"
echo "  - Total steps: 10,000"
echo "  - 预计时间: 3-6 小时"
echo ""
read -p "确认开始训练？(y/n) " -n 1 -r
echo

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "🚀 启动训练..."
    echo "=========================================="
    bash scripts/run_train_libero.sh
else
    echo ""
    echo "取消训练。你可以稍后运行："
    echo "  bash scripts/run_train_libero.sh"
fi

