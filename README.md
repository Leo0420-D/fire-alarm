# Fire Alarm — 实验室视觉大模型火焰识别系统

基于 **YOLOv8s + ConvNeXt-Tiny** 的实时火灾检测与分类系统，专为实验室场景设计，能够区分危险火焰与安全实验设备（本生灯、热台等），减少误报。

## 文件夹结构

```
fire-alarm/
├── app.py                       # Flask 拖拽检测网页入口
├── main.py                      # 实时摄像头/视频推理主入口
├── train.py                     # 训练入口（分类器 & 检测器）
├── detect_image.py              # 单张/批量图片检测脚本
├── requirements.txt             # Python 依赖
├── .gitignore
├── 启动检测网页.bat              # 一键启动网页检测界面
│
├── config/                      # 配置
│   ├── settings.py              # 全局参数（模型、路径、阈值、告警）
│   └── fire_detection.yaml      # YOLO 训练数据集配置
│
├── models/                      # 模型定义
│   ├── fire_detector.py         # YOLOv8 检测器封装
│   └── fire_classifier.py       # ConvNeXt-Tiny 分类器（4 类）
│
├── inference/                   # 推理管线
│   ├── pipeline.py              # 核心管线编排（采集→检测→分类→决策→告警）
│   ├── camera.py                # 摄像头/视频采集管理
│   ├── detector_thread.py       # 检测线程
│   ├── classifier_thread.py     # 分类线程
│   ├── decision_engine.py       # 滑动窗口告警决策（防误报）
│   ├── alert.py                 # 多通道告警（声音/Windows弹窗/Webhook/截图）
│   └── visualizer.py            # 检测结果可视化
│
├── training/                    # 训练
│   ├── train_classifier.py      # ConvNeXt 分类器训练循环
│   ├── train_detector.py        # YOLOv8 检测器微调
│   ├── losses.py                # Focal Loss 等损失函数
│   ├── metrics.py               # 评估指标（含安全性 FPR/FNR）
│   └── evaluate.py              # 模型评估脚本
│
├── utils/                       # 工具
│   ├── logging_config.py        # 日志配置（控制台 + 文件）
│   ├── helpers.py               # FPS 计数器、计时器
│   └── model_utils.py           # ONNX 导出、参数量统计
│
├── scripts/                     # 辅助脚本
│   ├── setup_env.bat            # 一键安装依赖
│   ├── run_demo.bat             # 一键启动实时检测
│   ├── download_weights.py      # 模型权重下载指引
│   └── convert_firenet.py       # FireNet 数据集 VOC → YOLO 格式转换
│
├── checkpoints/                 # 模型权重文件
│   ├── fire_detector.pt         # 微调后的 YOLOv8 检测器
│   ├── convnext_tiny_22k_1k_384.pth  # ConvNeXt 预训练权重
│   └── yolov8s.pt               # YOLOv8s 基础权重
│
├── data/                        # 数据
│   ├── raw/                     # 原始数据集（FireNet 等）
│   └── processed/               # 预处理后的数据（YOLO 格式）
│
├── alerts/                      # 告警截图输出
├── logs/                        # 运行日志
├── runs/                        # YOLO 训练运行记录
├── notebooks/                   # Jupyter 实验笔记
└── tests/                       # 单元测试
    └── test_decision_engine.py  # 决策引擎测试
```

## 使用说明

### 1. 环境安装

```bash
# 安装依赖
pip install -r requirements.txt

# 或双击 Windows 批处理
scripts/setup_env.bat
```

### 2. 下载模型权重

运行以下命令查看下载指引（需要 ConvNeXt 和 YOLO 权重）：

```bash
python scripts/download_weights.py
```

将下载的权重文件放入 `checkpoints/` 目录。

### 3. 启动检测

**方式一：网页拖拽检测（推荐快速体验）**

```bash
python app.py
# 或双击 启动检测网页.bat
# 浏览器访问 http://127.0.0.1:5000，拖入图片即可检测
```

**方式二：实时摄像头检测**

```bash
python main.py                          # 使用默认摄像头
python main.py --source 0               # 同上
python main.py --source video.mp4       # 检测视频文件
python main.py --source rtsp://...      # IP 摄像头
```

运行时按键：`q` 退出，`p` 暂停/恢复，`s` 截图。

**方式三：批量图片检测**

```bash
python detect_image.py data/processed/detect/images/val/
# 结果保存在 alerts/ 目录
```

### 4. 训练模型

**训练分类器（ConvNeXt，4 分类）：**

```bash
python train.py classifier \
  --train_dir data/processed/classify/train \
  --val_dir data/processed/classify/val \
  --epochs 50 --batch_size 16
```

**训练检测器（YOLOv8 微调）：**

```bash
python train.py detector \
  --data config/fire_detection.yaml \
  --epochs 100
```

### 5. 数据准备

使用 FireNet 数据集时，先转换为 YOLO 格式：

```bash
python scripts/convert_firenet.py
```

## 技术架构

```
摄像头/视频 → YOLOv8s 检测（火焰/烟雾区域）
    → ConvNeXt-Tiny 分类（危险火/安全设备/仅烟雾/无危险）
    → 滑动窗口决策引擎（N 帧中 M 帧确认才报警）
    → 多通道告警（声音 + 系统通知 + 截图 + Webhook）
```

- **检测器**：YOLOv8s，检测画面中的火焰、烟雾、实验设备区域
- **分类器**：ConvNeXt-Tiny，4 分类（dangerous_fire / safe_lab_equipment / smoke_only / no_hazard），用于二次确认，降低本生灯、热台等安全火源的误报
- **决策引擎**：基于滑动窗口的时间一致性判断，需要连续多帧确认为危险才触发临界告警
- **告警**：支持系统提示音、Windows Toast 通知、截图保存、HTTP Webhook 推送

## 依赖

- Python 3.10+
- PyTorch >= 2.0（GPU 推荐，CPU 可运行）
- ultralytics >= 8.0
- timm >= 0.9.0
- OpenCV, Flask, Albumentations, TensorBoard

完整依赖见 `requirements.txt`。
