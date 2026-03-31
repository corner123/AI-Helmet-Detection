🪖 YOLOv8 Helmet Detection System
基于 YOLOv8 的非机动车头盔佩戴智能检测系统 | 学术 / 竞赛 / 毕设通用

📖 项目简介
本项目基于 YOLOv8 目标检测算法，实现对非机动车骑行人员头盔佩戴状态的自动化、实时化、高精度检测。系统可完成图片 / 视频 / 摄像头流检测，并支持目标跟踪、违规统计与可视化 GUI 交互，适用于智慧交通、道路安全监管、交通执法辅助等场景。
核心解决问题
人工监管效率低、成本高、易漏检
非机动车头盔佩戴检测实时性要求高
小目标、复杂场景下检测精度不足

✨ 核心特性
🚀 超快实时检测：单阶段检测，GPU 下可达 30+ FPS
🎯 高精度识别：mAP@0.5 89.6%，佩戴精度 93.6%
🎬 多源输入支持：图片 / 视频 / 摄像头实时检测
🔍 目标跟踪：内置 ByteTrack，支持 ID 连续追踪
🖥️ 可视化 GUI：Tkinter 界面，一键操作、实时统计
📊 完整评估体系：混淆矩阵、PR 曲线、F1 曲线、损失曲线
🧩 易部署扩展：支持 ONNX/TensorRT 轻量化与边缘部署

🧱 系统架构
plaintext
用户界面层（GUI）
   ↓
业务逻辑层（图片/视频/跟踪/统计）
   ↓
模型推理层（YOLOv8 + 自定义训练权重）
GUI：Tkinter + 图像实时显示
算法：YOLOv8 (Anchor-free)
跟踪：ByteTrack (persist=True)
工具链：Ultralytics + OpenCV + cvzone
🧪 实验指标
表格
指标	数值
mAP@0.5	89.6%
佩戴头盔精确率	93.6%
未佩戴头盔精确率	85.6%
召回率	稳定可靠
训练轮数	100 epochs
输入尺寸	640×640

📂 项目结构
plaintext
Helmet_Detection/
├── gui_app.py              # 可视化交互主程序
├── helmet_detection_image.py # 图片检测脚本
├── helmet_detection_video.py # 视频/实时检测脚本
├── best.pt                  # 训练完成最优权重
├── requirements.txt         # 依赖环境
├── assets/                  # 演示图片、曲线、效果图
├── datasets/                # 数据集配置
└── README.md

🚀 快速开始
1. 克隆项目
bash
运行
git clone https://github.com/corner123/AI-Helmet_Detection.git
2. 安装依赖
bash
运行
pip install ultralytics opencv-python cvzone tkinter
3. 运行 GUI（推荐）
bash
运行
python gui_app.py
4. 命令行运行
bash
运行
# 图片检测
python helmet_detection_image.py
# 视频检测
python helmet_detection_video.py

📊 效果展示
图片检测：自动标注佩戴 / 未佩戴、置信度、边界框
视频检测：实时跟踪、连续 ID、违规计数
GUI 界面：操作简单、支持播放 / 暂停 / 统计
（可将你的效果图放入 assets 文件夹，直接展示）

🎯 应用场景
城市道路非机动车安全监管
智慧交通卡口自动执法
校园 / 园区电动车安全管理
交通监控中心辅助分析系统
毕业设计 / 学科竞赛

🔮 未来展望
模型轻量化：ONNX / TensorRT 加速
边缘部署：Jetson / 树莓派
多任务联合检测：闯红灯、逆行、载人
云端管理平台：数据统计、报表生成、告警推送

📄 License
MIT License本项目仅供学术研究、毕业设计、学习使用

🤝 致谢
Ultralytics YOLOv8
Roboflow 数据集
OpenCV 开源社区
