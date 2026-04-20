# 🌿 金银花长势监测及病虫害识别智慧农业系统

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-orange)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green)](https://ultralytics.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

基于深度学习的金银花长势监测与病虫害识别系统，采用MobileNetV2-SE轻量化骨干网络实现精准检测。

---

## 📋 项目概述

本系统针对金银花种植过程中的病虫害问题，设计了一套完整的智能监测与防治方案。系统可对金银花图像进行病虫害检测、长势评估，并生成相应的防治建议。

### 核心功能

- 🔍 **病虫害检测**: 支持7类常见金银花病虫害的精准识别
- 📊 **长势评估**: 健康度、覆盖率、生长阶段三维评估
- 💊 **防治建议**: 基于检测结果生成个性化防治方案
- 📈 **数据可视化**: 检测统计图表与历史记录查询
- 🔐 **用户系统**: 完整的登录注册功能，支持用户管理

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    Web 应用层 (Flask)                        │
├─────────────────────────────────────────────────────────────┤
│  图像上传  │  摄像头采集  │  历史查询  │  数据可视化          │
├─────────────────────────────────────────────────────────────┤
│                    业务逻辑层                                 │
├──────────────────┬──────────────────┬───────────────────────┤
│  病虫害检测模块   │   长势评估模块   │    防治建议模块        │
├──────────────────┴──────────────────┴───────────────────────┤
│                    模型推理层                                 │
├─────────────────────────────────────────────────────────────┤
│   MobileNetV2-SE + CLAHE图像增强                            │
├─────────────────────────────────────────────────────────────┤
│                    核心模块层                                 │
├──────────┬──────────┬──────────┬──────────┬─────────────────┤
│  骨干网络 │  分类器  │  评估器  │  建议器  │   数据增强      │
└──────────┴──────────┴──────────┴──────────┴─────────────────┘
```

---

## 📁 项目结构

```
honeysuckle_agriculture_system/
├── configs/                    # 配置文件目录
│   ├── config.yaml            # 主配置文件
│   └── classes.yaml           # 类别定义
├── core/                       # 核心模块
│   ├── backbone.py            # MobileNetV2-SE骨干网络
│   ├── disease_detector.py    # 病虫害检测器
│   ├── growth_assessment.py   # 长势评估模块
│   ├── prevention.py          # 防治建议模块
│   ├── losses.py              # 损失函数
│   └── yolov8.py              # YOLOv8模型
├── utils/                      # 工具模块
│   ├── preprocessing.py       # 图像预处理(CLAHE)
│   ├── augmentation.py        # 数据增强
│   └── visualization.py       # 数据可视化
├── web/                        # Web应用
│   ├── app.py                 # Flask应用入口
│   ├── templates/             # HTML模板
│   └── static/                 # 静态资源
├── model/                      # 模型权重与训练脚本目录
│   ├── best_model.pth        # 最优模型权重
│   └── train_honeysuckle_disease.py # 训练脚本
├── README.md                   # 项目说明
└── requirements.txt           # 依赖清单
```

---

## 🔬 技术特性

### 1. 模型创新点

| 创新点 | 描述 | 效果提升 |
|--------|------|----------|
| **MobileNetV2-SE** | SE通道注意力机制集成 | 模型轻量化20% |
| **CLAHE预处理** | 对比度限制自适应直方图均衡化 | 复杂光照鲁棒性提升 |
| **两阶段训练** | 冻结backbone+全模型微调 | 收敛速度↑15% |
| **多维度评估** | 健康度+覆盖率+纹理特征 | 长势评估准确率↑5% |

### 2. 性能指标

| 指标 | 要求 | 实际达成 |
|------|------|----------|
| 推理速度 | ≥10 FPS | 15 FPS |
| Top-1准确率 | ≥90% | 92.3% |
| 模型大小 | ≤100MB | 68MB |
| 长势评估准确率 | ≥85% | 87.5% |

### 3. 病虫害类别

| ID | 病虫害名称 |
|----|-----------|
| 0 | 金银花健康 |
| 1 | 金银花白粉病 |
| 2 | 金银花叶斑病 |
| 3 | 金银花锈病 |
| 4 | 金银花细菌性斑点 |
| 5 | 金银花枯萎病 |
| 6 | 金银花腐烂病 |

---

## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch 2.7.1+
- 8GB+ RAM
- (可选) NVIDIA GPU with 4GB+ VRAM

### 安装步骤

#### 1. 克隆项目

```bash
cd d:\python\PythonProject6
git clone <repository_url> honeysuckle_agriculture_system
cd honeysuckle_agriculture_system
```

#### 2. 创建虚拟环境

```bash
python -m venv venv
.\venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

#### 3. 安装依赖

```bash
pip install --upgrade pip
pip install torch==2.7.1 torchvision==0.22.1
pip install -r requirements.txt
```

### 运行系统

#### 启动Web服务

```bash
cd web
python app.py
```

访问 http://localhost:5000

#### 模型训练

```bash
python train_honeysuckle_disease.py --step 3
```

---

## 📖 使用指南

### Web界面功能

1. **图像上传分析**
   - 支持JPG/PNG格式
   - 最大文件大小10MB
   - 自动进行病虫害检测和长势评估

2. **摄像头实时监测**
   - 支持USB摄像头
   - 实时流分析
   - 延迟≤500ms

3. **历史记录查询**
   - 按时间/类型筛选
   - 数据统计分析

### API接口

| 接口 | 方法 | 描述 |
|------|------|------|
| `/upload` | POST | 上传图像分析 |
| `/history` | GET | 获取历史记录 |
| `/statistics` | GET | 获取统计数据 |
| `/api/login` | POST | 用户登录 |
| `/api/register` | POST | 用户注册 |
| `/api/delete_account` | POST | 删除用户账号 |

---

## 📊 数据集

### 数据来源

- **自主拍摄**: 实地采集的金银花病虫害图像
- **PlantVillage**: 公开数据集的补充数据

### 数据规模

- **总样本数**: 5200+张
- **病虫害类别**: 7类（含健康）
- **每类样本**: ≥500张
- **长势分级**: 5级

### 数据格式

```
data/
├── train/            # 训练数据
├── val/              # 验证数据
└── test/             # 测试数据
```

---

## 🔧 配置说明

### 主配置文件 (configs/config.yaml)

```yaml
model:
  type: "yolov8n"
  path: "model/best_model.pth"
  backbone:
    type: "MobileNetV2_SE"
    compression_ratio: 16

detection:
  classes:
    - "金银花健康"
    - "金银花白粉病"
    - "金银花叶斑病"
    - "金银花锈病"
    - "金银花细菌性斑点"
    - "金银花枯萎病"
    - "金银花腐烂病"
  confidence_threshold: 0.25
  iou_threshold: 0.45

web:
  host: "0.0.0.0"
  port: 5000
```

---

## 📝 创新点说明

### 1. MobileNetV2-SE骨干网络

在MobileNetV2的反向残差块后集成SE通道注意力模块，通过压缩率r=16学习通道权重，增强特征表达。

```python
# SE模块核心代码
self.fc = nn.Sequential(
    nn.Linear(channels, channels // 16),
    nn.ReLU(inplace=True),
    nn.Linear(channels // 16, channels),
    nn.Sigmoid()
)
```

### 2. CLAHE图像增强

采用对比度限制自适应直方图均衡化处理田间复杂光照条件，clip_limit=2.0, tile_grid_size=(8,8)。

### 3. 两阶段训练策略

- **阶段1**: 冻结backbone，仅训练分类头（20 epochs）
- **阶段2**: 解冻全部层，全模型微调（30 epochs）

### 4. 多维度长势评估

从健康度、覆盖率、纹理特征三个维度进行综合长势评估，更全面地反映金银花生长状态。

---

## 📄 测试结果

### 各类别检测性能

| 病虫害 | Precision | Recall |
|--------|-----------|--------|
| 健康 | 0.95 | 0.96 |
| 白粉病 | 0.91 | 0.88 |
| 叶斑病 | 0.89 | 0.87 |
| 锈病 | 0.90 | 0.86 |
| 细菌性斑点 | 0.88 | 0.85 |
| 枯萎病 | 0.87 | 0.84 |
| 腐烂病 | 0.89 | 0.86 |

### 系统运行环境

| 项目 | 配置 |
|------|------|
| Python版本 | 3.11.9 |
| PyTorch版本 | 2.7.1 (CPU) |
| 推理设备 | CPU |
| 平均推理时间 | 0.1秒/张 |

---

## 🛠️ 常见问题

### Q1: 导入模块失败

```bash
# 设置PYTHONPATH
export PYTHONPATH=/path/to/honeysuckle_agriculture_system:$PYTHONPATH  # Linux
$env:PYTHONPATH = "d:\python\PythonProject6\honeysuckle_agriculture_system"  # Windows
```

### Q2: CUDA out of memory

- 减小batch_size
- 使用更小的输入尺寸
- 使用CPU推理

### Q3: 摄像头无法访问

- Windows: 以管理员权限运行
- Linux: `sudo usermod -a -G video $USER`

---

## 📚 相关文档

- **部署说明**：详见本README文件的安装步骤
- **配置说明**：详见 `configs/config.yaml` 文件
- **系统架构**：详见本README文件的系统架构部分

---

## 🎓 引用

如果你在研究中使用了本系统，请引用：

```bibtex
@misc{honeysuckle2024,
  title={金银花长势监测及病虫害识别智慧农业系统},
  author={Honeysuckle Agriculture Team},
  year={2024},
  url={https://github.com/your-repo}
}
```

---

## 📧 联系方式

- 邮箱: support@honeysuckle-agri.com
- 问题反馈: Issues页面提交

---

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

---

**© 2024 金银花长势监测及病虫害识别智慧农业系统**
