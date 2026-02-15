# 1. 创建项目根目录并进入
mkdir -p AeroVib_Decouple && cd AeroVib_Decouple

# 2. 一次性创建所有子文件夹 (使用花括号扩展)
mkdir -p {config,data,logs,models,picture}

# 3. 创建 train.py 以及建议配套的 Python 脚本和配置文件
# train.py: 训练主程序
# model.py: 定义自编码器/U-Net网络结构
# dataset.py: 定义 PyTorch Dataset 类，用于读取 .mat 文件
# utils.py: 存放损失函数、可视化等辅助函数
# inference.py: 用于训练后加载模型进行推理和画图
# requirements.txt: 记录环境依赖
# config/config.yaml: 存放超参数
touch train.py model.py dataset.py utils.py inference.py requirements.txt config/config.yaml

# 做5通道输入测试
# 基频、低压倍频、高压倍频、组合频、噪声