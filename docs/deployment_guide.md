# 金银花长势监测及病虫害识别系统部署指南

## 系统部署文档

**GitHub仓库**: [https://github.com/huaiyangharden-maker/honeysuckle-agriculture-system](https://github.com/huaiyangharden-maker/honeysuckle-agriculture-system)

**更新日期**: 2026-04-18

---

## 目录

1. [系统要求](#系统要求)
2. [Windows 部署](#windows-部署)
3. [Linux 部署](#linux-部署)
4. [环境配置详解](#环境配置详解)
5. [验证安装](#验证安装)
6. [运行系统](#运行系统)
7. [常见问题](#常见问题)

---

## 系统要求

### 硬件要求

| 组件 | 最低配置 | 推荐配置 |
|------|----------|----------|
| CPU | Intel i5 / Ryzen 5 | Intel i7 / Ryzen 7 |
| 内存 | 8GB | 16GB |
| 显卡 | 无要求 | NVIDIA GTX 1060+ (4GB) |
| 存储 | 10GB 可用空间 | 20GB+ 可用空间 |

### 软件要求

- Python 3.8+
- CUDA 11.3+ (如需GPU支持)
- cuDNN 8.0+ (如需GPU支持)

---

## 安装方法

### 1. 从 GitHub 克隆项目

#### Windows
```powershell
# 克隆仓库
git clone https://github.com/huaiyangharden-maker/honeysuckle-agriculture-system
cd honeysuckle-agriculture-system

# 创建虚拟环境
python -m venv venv
.\venv\Scripts\activate
```

#### Linux
```bash
# 克隆仓库
git clone https://github.com/huaiyangharden-maker/honeysuckle-agriculture-system
cd honeysuckle-agriculture-system

# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate
```

### 2. 安装依赖

```bash
# 升级 pip
pip install --upgrade pip

# 安装 PyTorch (CPU 版本)
pip install torch==1.13.1 torchvision==0.14.1

# 安装 PyTorch (GPU 版本，如需要)
pip install torch==1.13.1+cu113 torchvision==0.14.1+cu113 -f https://download.pytorch.org/whl/torch_stable.html

# 安装其他依赖
pip install -r requirements.txt
```

#### 3. 安装依赖

```powershell
# 升级 pip
pip install --upgrade pip

# 安装 PyTorch (CPU 版本)
pip install torch==1.13.1 torchvision==0.14.1

# 安装 PyTorch (GPU 版本，如需要)
pip install torch==1.13.1+cu113 torchvision==0.14.1+cu113 -f https://download.pytorch.org/whl/torch_stable.html

# 安装其他依赖
pip install -r requirements.txt
```

#### 4. 验证 PyTorch 安装

```powershell
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

### 方法二：使用 Anaconda

#### 1. 安装 Anaconda

从 [Anaconda 官网](https://www.anaconda.com/products/individual) 下载安装。

#### 2. 创建环境

打开 Anaconda Prompt：

```powershell
cd d:\python\PythonProject6\新项目\honeysuckle_agriculture_system

# 创建新环境
conda create -n honeysuckle python=3.10

# 激活环境
conda activate honeysuckle
```

#### 3. 安装依赖

```powershell
# 安装 PyTorch (CPU)
conda install pytorch==1.13.1 torchvision==0.14.1 cpuonly -c pytorch

# 安装 PyTorch (GPU)
conda install pytorch==1.13.1 torchvision==0.14.1 pytorch-cuda=11.6 -c pytorch -c nvidia

# 安装其他依赖
pip install ultralytics==8.0.200 opencv-python==4.8.1.78
pip install flask==2.3.3 werkzeug==2.3.7 pillow==10.0.1
pip install numpy==1.24.3 matplotlib==3.8.0 pandas==2.1.1
pip install pyyaml scikit-learn psutil tqdm
```

---

## Linux 部署

### Ubuntu 20.04 / 22.04

#### 1. 更新系统

```bash
sudo apt update
sudo apt upgrade -y
```

#### 2. 安装 Python 和相关工具

```bash
sudo apt install -y python3.10 python3-pip python3-venv
sudo apt install -y libgl1-mesa-glx libglib2.0-0
```

#### 3. 创建虚拟环境

```bash
cd /path/to/honeysuckle_agriculture_system

python3 -m venv venv
source venv/bin/activate
```

#### 4. 安装依赖

```bash
# 安装 PyTorch (CPU)
pip install torch==1.13.1 torchvision==0.14.1

# 安装 PyTorch (GPU)
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 -f https://download.pytorch.org/whl/torch_stable.html

# 安装其他依赖
pip install -r requirements.txt
```

### CentOS 7 / 8

```bash
# 安装依赖
sudo yum install -y python3 python3-pip mesa-libGL glib2

# 创建虚拟环境
cd /path/to/honeysuckle_agriculture_system
python3 -m venv venv
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

---

## 环境配置详解

### 配置文件说明

项目配置文件位于 `configs/` 目录：

- `config.yaml`: 主配置文件
- `classes.yaml`: 类别定义文件

### 关键配置项

```yaml
# 模型配置
model:
  type: "yolov8n"
  backbone:
    type: "MobileNetV2_SE"

# 检测配置
detection:
  confidence_threshold: 0.25
  iou_threshold: 0.45

# Web配置
web:
  host: "0.0.0.0"
  port: 5000

# 摄像头配置
camera:
  fps: 30
  resolution: [640, 480]
```

### 环境变量（可选）

```bash
# 设置 Python 路径
export PYTHONPATH=/path/to/honeysuckle_agriculture_system:$PYTHONPATH

# 设置 CUDA 设备（仅 GPU 版本）
export CUDA_VISIBLE_DEVICES=0

# 设置 PyTorch 线程数
export OMP_NUM_THREADS=4
```

---

## 验证安装

### 1. 验证 Python 环境

```bash
python --version
pip --version
```

### 2. 验证 PyTorch

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

### 3. 验证其他依赖

```bash
python -c "import cv2; import flask; import yaml; import ultralytics; print('All dependencies OK')"
```

### 4. 运行单元测试

```bash
cd /path/to/honeysuckle_agriculture_system

# 测试骨干网络
python -c "from core.backbone import MobileNetV2SE; print('Backbone OK')"

# 测试检测器
python -c "from core.disease_detector import DiseaseDetector; print('Detector OK')"

# 测试预处理器
python -c "from utils.preprocessing import ImagePreprocessor; print('Preprocessor OK')"
```

---

## 运行系统

### 方式一：Web 界面

```bash
cd /path/to/honeysuckle_agriculture_system/web

# 运行 Flask 应用
python app.py
```

访问地址：
- 本机：http://localhost:5000
- 局域网：http://<your_ip>:5000

### 方式二：命令行推理

```bash
cd /path/to/honeysuckle_agriculture_system

# 单张图像推理
python inference.py --image path/to/image.jpg --output outputs

# 使用自定义模型
python inference.py --image path/to/image.jpg --model outputs/best.pt --output outputs

# 导出 ONNX 模型
python inference.py --export-onnx --onnx-output model.onnx
```

### 方式三：训练模型

```bash
cd /path/to/honeysuckle_agriculture_system

# 自定义训练
python train.py --data-path data/train --val-path data/val --epochs 100 --batch-size 16

# 使用 ultralytics 训练
python train.py --use-ultralytics --epochs 100
```

---

## 常见问题

### Q1: 导入模块失败 (ModuleNotFoundError)

**原因**: Python 路径未正确设置

**解决方案**:
```bash
# Linux/Mac
export PYTHONPATH=/path/to/honeysuckle_agriculture_system:$PYTHONPATH

# Windows PowerShell
$env:PYTHONPATH = "d:\python\PythonProject6\新项目\honeysuckle_agriculture_system"
```

### Q2: CUDA out of memory

**原因**: GPU 显存不足

**解决方案**:
1. 减小 batch size
2. 使用更小的输入尺寸
3. 使用 CPU 进行推理

```python
# 在代码中设置
torch.cuda.empty_cache()
```

### Q3: OpenCV 读取图像失败

**原因**: 缺少系统库依赖

**解决方案**:
```bash
# Ubuntu
sudo apt install libgl1-mesa-glx libglib2.0-0

# Windows
# 重新安装 opencv-python
pip uninstall opencv-python
pip install opencv-python
```

### Q4: Flask 应用无法启动

**原因**: 端口被占用或权限不足

**解决方案**:
```bash
# 检查端口占用
netstat -an | grep 5000

# 使用其他端口
python app.py --port 5001

# Windows 防火墙问题
# 以管理员身份运行 PowerShell
```

### Q5: 摄像头无法访问

**原因**: 缺少摄像头权限或驱动

**解决方案**:
```bash
# Linux - 添加用户到 video 组
sudo usermod -a -G video $USER

# Windows - 确保摄像头驱动已安装
# 在浏览器中测试摄像头是否正常工作
```

### Q6: 训练时loss不下降

**原因**: 学习率不当或数据问题

**解决方案**:
1. 检查数据标注是否正确
2. 调整学习率
3. 增加训练 epochs
4. 检查损失函数配置

### Q7: 模型文件过大

**原因**: 未进行模型优化

**解决方案**:
```bash
# 导出 ONNX 模型
python inference.py --export-onnx --onnx-output model.onnx

# 使用量化
python -c "import torch; model = torch.load('model.pt'); torch.save(model, 'model_quantized.pt')"
```

---

## 快速启动脚本

### Windows (start.bat)

```batch
@echo off
cd /d %~dp0
echo 激活虚拟环境...
call venv\Scripts\activate
echo 启动 Web 服务...
cd web
python app.py
pause
```

### Linux (start.sh)

```bash
#!/bin/bash
cd "$(dirname "$0")"
echo "激活虚拟环境..."
source venv/bin/activate
echo "启动 Web 服务..."
cd web
python app.py
```

---

## 技术支持

如遇到其他问题，请检查：
1. 查看 `outputs/` 目录下的日志文件
2. 检查控制台输出的错误信息
3. 确认所有依赖版本兼容

---

## 下一步

- 阅读 [README.md](README.md) 了解完整项目信息
- 查看 `docs/` 目录下的详细技术文档
- 准备金银花病虫害数据集进行训练
