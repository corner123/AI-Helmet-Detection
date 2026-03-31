"""
AI Helmet Detection System - GUI Application
基于 YOLOv8 的摩托车头盔佩戴检测系统
"""

import cv2
import math
import cvzone
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import numpy as np
from ultralytics import YOLO
import threading
import os


def cv2_add_chinese_text(img, text, position, textColor=(0, 255, 0), textSize=30):
    """在 OpenCV 图像上添加中文文本"""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype("simhei.ttf", textSize)  # 使用黑体
    draw.text(position, text, textColor, font=font)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


class HelmetDetectionApp:
    """头盔检测系统主应用"""

    def __init__(self, root):
        self.root = root
        self.root.title("AI Helmet Detection System - 头盔佩戴检测系统")
        self.root.geometry("1200x800")
        self.root.configure(bg="#1a1a2e")

        # 加载 YOLO 模型
        self.model_path = "Weights/best.pt"
        if os.path.exists(self.model_path):
            self.model = YOLO(self.model_path)
            self.model_loaded = True
        else:
            self.model = None
            self.model_loaded = False
            messagebox.showerror("错误", f"未找到模型文件：{self.model_path}")

        self.class_names = ['With Helmet', 'Without Helmet']
        self.class_names_cn = ['已佩戴头盔', '未佩戴头盔']

        # 视频相关变量
        self.video_path = None
        self.cap = None
        self.is_playing = False
        self.stop_flag = False

        # 检测频率控制
        self.skip_frames = 0  # 0=每帧检测，2=每 3 帧检测 1 次
        self.frame_counter = 0
        self.last_results = None

        # 当前媒体类型
        self.media_type = None  # 'image' or 'video'
        self.current_image = None

        # 创建界面
        self.setup_ui()

    def setup_ui(self):
        """设置用户界面"""
        # 顶部标题栏
        title_frame = tk.Frame(self.root, bg="#0f0f1a", height=60)
        title_frame.pack(fill=tk.X, padx=10, pady=10)

        title_label = tk.Label(
            title_frame,
            text="🚀 AI Helmet Detection System  |  头盔佩戴检测系统",
            font=("Arial", 18, "bold"),
            bg="#0f0f1a",
            fg="#00eaff"
        )
        title_label.pack(pady=15)

        # 主内容区
        main_frame = tk.Frame(self.root, bg="#1a1a2e")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 左侧控制面板
        control_frame = tk.LabelFrame(
            main_frame, text="控制面板", font=("Arial", 12, "bold"),
            bg="#16213e", fg="#00eaff", padx=15, pady=15
        )
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        # 模型状态
        status_frame = tk.Frame(control_frame, bg="#16213e")
        status_frame.pack(fill=tk.X, pady=(0, 20))

        tk.Label(
            status_frame, text="模型状态:",
            font=("Arial", 11), bg="#16213e", fg="#ffffff"
        ).pack(anchor=tk.W)

        self.status_label = tk.Label(
            status_frame,
            text="✅ 已加载" if self.model_loaded else "❌ 未加载",
            font=("Arial", 11, "bold"),
            bg="#16213e",
            fg="#00ff00" if self.model_loaded else "#ff0000"
        )
        self.status_label.pack(anchor=tk.W)

        # 上传按钮区域
        upload_frame = tk.LabelFrame(
            control_frame, text="上传媒体", font=("Arial", 11, "bold"),
            bg="#16213e", fg="#00eaff", padx=10, pady=10
        )
        upload_frame.pack(fill=tk.X, pady=(0, 20))

        self.btn_upload_image = tk.Button(
            upload_frame, text="📁 上传图片",
            command=self.upload_image,
            bg="#00eaff", fg="#000000",
            font=("Arial", 11, "bold"),
            cursor="hand2", padx=20, pady=10
        )
        self.btn_upload_image.pack(fill=tk.X, pady=5)

        self.btn_upload_video = tk.Button(
            upload_frame, text="🎬 上传视频",
            command=self.upload_video,
            bg="#00eaff", fg="#000000",
            font=("Arial", 11, "bold"),
            cursor="hand2", padx=20, pady=10
        )
        self.btn_upload_video.pack(fill=tk.X, pady=5)

        # 视频控制按钮
        video_control_frame = tk.LabelFrame(
            control_frame, text="视频控制", font=("Arial", 11, "bold"),
            bg="#16213e", fg="#00eaff", padx=10, pady=10
        )
        video_control_frame.pack(fill=tk.X, pady=(0, 20))

        # 检测频率选择
        freq_frame = tk.Frame(control_frame, bg="#16213e")
        freq_frame.pack(fill=tk.X, pady=(0, 10))
        tk.Label(freq_frame, text="检测频率:", font=("Arial", 10),
                bg="#16213e", fg="#ffffff").pack(side=tk.LEFT)
        self.freq_var = tk.StringVar(value="每帧检测")
        freq_combo = ttk.Combobox(freq_frame, textvariable=self.freq_var,
                                  values=["每帧检测", "3 帧 1 次", "5 帧 1 次"],
                                  state="readonly", width=10)
        freq_combo.pack(side=tk.LEFT, padx=5)
        freq_combo.bind("<<ComboboxSelected>>", lambda e: None)

        self.btn_play = tk.Button(
            video_control_frame, text="▶️ 播放",
            command=self.play_video,
            bg="#00ff88", fg="#000000",
            font=("Arial", 11, "bold"),
            cursor="hand2", padx=15, pady=8,
            state=tk.DISABLED
        )
        self.btn_play.pack(fill=tk.X, pady=5)

        self.btn_stop = tk.Button(
            video_control_frame, text="⏹️ 停止",
            command=self.stop_video,
            bg="#ff4444", fg="#ffffff",
            font=("Arial", 11, "bold"),
            cursor="hand2", padx=15, pady=8,
            state=tk.DISABLED
        )
        self.btn_stop.pack(fill=tk.X, pady=5)

        # 检测结果统计
        stats_frame = tk.LabelFrame(
            control_frame, text="检测统计", font=("Arial", 11, "bold"),
            bg="#16213e", fg="#00eaff", padx=10, pady=10
        )
        stats_frame.pack(fill=tk.BOTH, expand=True)

        self.lbl_with_helmet = tk.Label(
            stats_frame, text="已佩戴：0",
            font=("Arial", 12), bg="#16213e", fg="#00ff00"
        )
        self.lbl_with_helmet.pack(anchor=tk.W, pady=3)

        self.lbl_without_helmet = tk.Label(
            stats_frame, text="未佩戴：0",
            font=("Arial", 12), bg="#16213e", fg="#ff0000"
        )
        self.lbl_without_helmet.pack(anchor=tk.W, pady=3)

        # 右侧显示区域
        display_frame = tk.LabelFrame(
            main_frame, text="检测画面", font=("Arial", 12, "bold"),
            bg="#16213e", fg="#00eaff", padx=10, pady=10
        )
        display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.lbl_display = tk.Label(
            display_frame,
            text="请上传图片或视频",
            font=("Arial", 14),
            bg="#0f0f1a",
            fg="#888888"
        )
        self.lbl_display.pack(fill=tk.BOTH, expand=True)

        # 底部状态栏
        self.status_bar = tk.Label(
            self.root, text="就绪",
            font=("Arial", 10),
            bg="#0f0f1a", fg="#888888",
            anchor=tk.W, padx=10, pady=5
        )
        self.status_bar.pack(fill=tk.X, padx=10, pady=(0, 10))

    def upload_image(self):
        """上传图片进行检测"""
        file_path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("所有文件", "*.*")
            ]
        )

        if file_path:
            self.stop_video()
            self.media_type = 'image'
            self.status_bar.config(text=f"正在处理图片：{os.path.basename(file_path)}")

            # 读取图片
            img = cv2.imread(file_path)
            if img is None:
                messagebox.showerror("错误", "无法读取图片文件")
                return

            # 执行检测
            results = self.model(img)

            # 统计结果
            with_helmet_count = 0
            without_helmet_count = 0

            # 绘制检测结果
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    w, h = x2 - x1, y2 - y1
                    cvzone.cornerRect(img, (x1, y1, w, h))
                    conf = math.ceil((box.conf[0] * 100)) / 100
                    cls = int(box.cls[0])

                    if conf > 0.3:
                        if cls == 0:
                            with_helmet_count += 1
                            color = (0, 255, 0)
                        else:
                            without_helmet_count += 1
                            color = (0, 0, 255)

                        # 使用支持中文的文本绘制
                        label = f'{self.class_names_cn[cls]} {conf:.2f}'
                        img = cv2_add_chinese_text(img, label, (x1, y1 - 10), textColor=tuple(reversed(color)), textSize=24)

            # 更新统计
            self.update_stats(with_helmet_count, without_helmet_count)

            # 显示结果
            self.display_image(img)
            self.status_bar.config(text="图片检测完成")

    def upload_video(self):
        """上传视频进行检测"""
        file_path = filedialog.askopenfilename(
            title="选择视频",
            filetypes=[
                ("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("所有文件", "*.*")
            ]
        )

        if file_path:
            self.stop_video()
            self.video_path = file_path
            self.media_type = 'video'
            self.btn_play.config(state=tk.NORMAL)
            self.status_bar.config(text=f"已加载视频：{os.path.basename(file_path)}，请点击播放")

            # 显示第一帧预览
            self.cap = cv2.VideoCapture(file_path)
            ret, frame = self.cap.read()
            if ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.display_image(frame)
            self.cap.release()

    def play_video(self):
        """播放视频并检测"""
        if self.video_path is None:
            return

        if self.is_playing:
            return

        self.is_playing = True
        self.stop_flag = False
        self.btn_play.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.status_bar.config(text="正在播放视频...")

        # 在新线程中播放视频
        thread = threading.Thread(target=self._video_detection_loop)
        thread.daemon = True
        thread.start()

    def _video_detection_loop(self):
        """视频检测循环"""
        self.cap = cv2.VideoCapture(self.video_path)

        # 根据频率设置跳帧数
        freq_map = {"每帧检测": 0, "3 帧 1 次": 2, "5 帧 1 次": 4}
        self.skip_frames = freq_map.get(self.freq_var.get(), 0)
        self.frame_counter = 0
        self.last_results = None

        while self.cap.isOpened() and not self.stop_flag:
            ret, frame = self.cap.read()
            if not ret:
                break

            # 决定是否进行推理检测
            need_detect = (self.skip_frames == 0 or self.frame_counter % (self.skip_frames + 1) == 0)

            if need_detect:
                # 执行检测
                results = self.model.track(frame, persist=True, conf=0.4)
                self.last_results = results
            else:
                results = self.last_results

            # 统计
            with_helmet_count = 0
            without_helmet_count = 0

            if results is not None:
                for r in results:
                    boxes = r.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0]
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                        w, h = x2 - x1, y2 - y1
                        cvzone.cornerRect(frame, (x1, y1, w, h))
                        conf = math.ceil((box.conf[0] * 100)) / 100
                        cls = int(box.cls[0])

                        track_id = 0
                        if box.id is not None:
                            track_id = int(box.id[0])

                        if conf > 0.3:
                            if cls == 0:
                                with_helmet_count += 1
                                color = (0, 255, 0)
                            else:
                                without_helmet_count += 1
                                color = (0, 0, 255)

                            # 使用支持中文的文本绘制
                            label = f'ID:{track_id} {self.class_names_cn[cls]}'
                            frame = cv2_add_chinese_text(frame, label, (max(0, x1), max(35, y1)), textColor=tuple(reversed(color)), textSize=20)

            # 更新统计
            self.root.after(0, self.update_stats, with_helmet_count, without_helmet_count)

            # 显示帧
            self.root.after(0, self.display_image, frame)

            self.frame_counter += 1
            # 控制帧率（略低于视频原生帧率）
            cv2.waitKey(1)

        self.cap.release()
        self.root.after(0, self._video_stopped)

    def _video_stopped(self):
        """视频播放结束"""
        self.is_playing = False
        self.btn_play.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.status_bar.config(text="视频播放完成")

    def stop_video(self):
        """停止视频播放"""
        self.stop_flag = True
        self.is_playing = False
        self.btn_play.config(state=tk.NORMAL)
        self.btn_stop.config(state=tk.DISABLED)
        self.status_bar.config(text="已停止")

    def display_image(self, img):
        """在界面上显示图片"""
        # BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 调整大小以适应显示区域
        img_pil = Image.fromarray(img_rgb)

        # 获取显示区域大小
        display_width = self.lbl_display.winfo_width()
        display_height = self.lbl_display.winfo_height()

        if display_width > 1 and display_height > 1:
            # 保持宽高比缩放
            img_ratio = img_pil.width / img_pil.height
            display_ratio = display_width / display_height

            if img_ratio > display_ratio:
                new_width = display_width - 20
                new_height = int(new_width / img_ratio)
            else:
                new_height = display_height - 20
                new_width = int(new_height * img_ratio)

            img_pil = img_pil.resize((new_width, new_height), Image.Resampling.LANCZOS)

        # 转换为 PhotoImage
        photo = ImageTk.PhotoImage(img_pil)
        self.current_image = photo  # 保持引用

        # 更新标签
        self.lbl_display.config(image=photo, text="")

    def update_stats(self, with_helmet, without_helmet):
        """更新检测统计"""
        self.lbl_with_helmet.config(text=f"已佩戴：{with_helmet}")
        self.lbl_without_helmet.config(text=f"未佩戴：{without_helmet}")

    def on_closing(self):
        """关闭窗口时的清理"""
        self.stop_video()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = HelmetDetectionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
