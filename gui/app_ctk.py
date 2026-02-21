# -*- coding: utf-8 -*-
"""
桌面主界面（CustomTkinter 版）：训练、评估、实时检测、关于。现代圆角与统一主题。
"""
import os
import queue
import re
import threading
from tkinter import filedialog, messagebox
import tkinter as tk

import customtkinter as ctk

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = ImageTk = None  # 可选依赖，检测页需要

GUI_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(GUI_DIR)

PAD = 14
PAD_SM = 8


def _config_path(name: str) -> str:
    if name.startswith("intersection/"):
        return os.path.join("config", name)
    return os.path.join("config", name)


def _list_checkpoints() -> list:
    cp_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    if not os.path.isdir(cp_dir):
        return []
    return [os.path.join("checkpoints", n) for n in sorted(os.listdir(cp_dir)) if n.endswith(".pt")]


class AppCtk:
    def __init__(self):
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.root = ctk.CTk()
        self.root.title("DQN 机非混行信号灯优化系统")
        self.root.minsize(820, 600)
        self.root.geometry("980x660")
        self.root.configure(fg_color=("#e0e0e0", "#1a1a2e"))

        # 字体需在根窗口创建后定义
        self.FONT_TITLE = ctk.CTkFont(family="Microsoft YaHei UI", size=18, weight="bold")
        self.FONT_HEAD = ctk.CTkFont(family="Microsoft YaHei UI", size=13, weight="bold")
        self.FONT_BODY = ctk.CTkFont(family="Microsoft YaHei UI", size=12)
        self.FONT_MONO = ctk.CTkFont(family="Consolas", size=11)

        self._train_stop = threading.Event()
        self._train_thread = None
        self._eval_stop = threading.Event()
        self._eval_thread = None
        self._detect_stop = threading.Event()
        self._detect_thread = None
        self._detect_result_queue = queue.Queue(maxsize=10)
        self._photo = None
        self._last_frame_img = None  # 保存最后一帧，用于窗口大小变化时重新缩放
        self._resource_mode = "自动"

        self._build_ui()
        self._poll_train_queue()
        self._poll_eval_queue()
        self._poll_detect_queue()

    def _build_ui(self):
        self.tabview = ctk.CTkTabview(self.root, width=900, height=580, corner_radius=12, fg_color=("#f0f0f0", "#16213e"))
        self.tabview.pack(fill="both", expand=True, padx=16, pady=16)
        self.tabview.add("训练")
        self.tabview.add("评估")
        self.tabview.add("实时检测与调灯")
        self.tabview.add("关于")
        self.tabview.set("训练")

        self._build_train_frame(self.tabview.tab("训练"))
        self._build_eval_frame(self.tabview.tab("评估"))
        self._build_detect_frame(self.tabview.tab("实时检测与调灯"))
        self._build_about_frame(self.tabview.tab("关于"))

    def _build_train_frame(self, parent):
        ctk.CTkLabel(parent, text="模型训练", font=self.FONT_TITLE, text_color=("#1a1a2e", "#4fc3f7")).pack(anchor="w")
        ctk.CTkLabel(parent, text="选择训练配置并启动训练，支持中途停止。性能模式可减轻 CPU/GPU 占用。", font=self.FONT_BODY, text_color=("gray20", "gray70")).pack(anchor="w", pady=(0, PAD))
        
        # 控制面板：更紧凑的布局
        control_panel = ctk.CTkFrame(parent, fg_color=("gray95", "#1a2744"), corner_radius=8)
        control_panel.pack(fill="x", pady=(0, PAD))
        row0 = ctk.CTkFrame(control_panel, fg_color="transparent")
        row0.pack(fill="x", padx=PAD, pady=PAD_SM)
        ctk.CTkLabel(row0, text="性能模式", font=self.FONT_HEAD).pack(side="left", padx=(0, PAD_SM))
        self.resource_combo = ctk.CTkComboBox(row0, values=["自动", "省电", "平衡", "高性能"], width=100, command=lambda v: setattr(self, "_resource_mode", v))
        self.resource_combo.pack(side="left", padx=(0, PAD))
        self.resource_combo.set("自动")
        ctk.CTkLabel(row0, text="训练配置", font=self.FONT_HEAD).pack(side="left", padx=(PAD, PAD_SM))
        try:
            from env.config_loader import list_train_configs
            configs = list_train_configs() or ["train.yaml"]
        except Exception:
            configs = ["train.yaml"]
        self.train_config_combo = ctk.CTkComboBox(row0, values=configs, width=200)
        self.train_config_combo.pack(side="left", padx=(0, PAD))
        if configs:
            self.train_config_combo.set(configs[0])
        # 预设场景：一键切换典型工况
        ctk.CTkLabel(row0, text="Preset", font=self.FONT_HEAD).pack(side="left", padx=(PAD, PAD_SM))
        self.train_preset_combo = ctk.CTkComboBox(row0, values=["无", "十字-常规流量", "十字-高峰", "T型-常规流量"], width=140,
                                                 command=self._on_train_preset_change)
        self.train_preset_combo.pack(side="left", padx=(0, PAD))
        self.train_preset_combo.set("无")
        self.train_start_btn = ctk.CTkButton(row0, text="开始训练", font=self.FONT_BODY, width=100, fg_color="#2e7d32", hover_color="#1b5e20", command=self._on_train_start)
        self.train_start_btn.pack(side="left", padx=(PAD, PAD_SM))
        self.train_stop_btn = ctk.CTkButton(row0, text="停止", font=self.FONT_BODY, width=70, fg_color="#c62828", hover_color="#b71c1c", state="disabled", command=self._on_train_stop)
        self.train_stop_btn.pack(side="left", padx=(0, PAD))

        # 进度与指标面板
        progress_panel = ctk.CTkFrame(parent, fg_color=("gray95", "#1a2744"), corner_radius=8)
        progress_panel.pack(fill="x", pady=(0, PAD))
        progress_inner = ctk.CTkFrame(progress_panel, fg_color="transparent")
        progress_inner.pack(fill="x", padx=PAD, pady=PAD_SM)
        ctk.CTkLabel(progress_inner, text="进度", font=self.FONT_HEAD).pack(anchor="w", pady=(0, 4))
        self.train_progress = ctk.CTkProgressBar(progress_inner, width=400, height=14, corner_radius=7, progress_color="#4fc3f7")
        self.train_progress.pack(fill="x", pady=(0, 4))
        self.train_progress.set(0)
        progress_row = ctk.CTkFrame(progress_inner, fg_color="transparent")
        progress_row.pack(fill="x")
        self.train_progress_label = ctk.CTkLabel(progress_row, text="0 / 0", font=self.FONT_BODY)
        self.train_progress_label.pack(side="left")
        self._train_metrics_label = ctk.CTkLabel(progress_row, text="", font=self.FONT_BODY, text_color=("gray50", "gray60"))
        self._train_metrics_label.pack(side="right")

        # 训练曲线：更大的显示区域
        curve_panel = ctk.CTkFrame(parent, fg_color=("gray95", "#1a2744"), corner_radius=8)
        curve_panel.pack(fill="both", expand=True, pady=(0, PAD))
        curve_header = ctk.CTkFrame(curve_panel, fg_color="transparent")
        curve_header.pack(fill="x", padx=PAD, pady=(PAD_SM, 4))
        ctk.CTkLabel(curve_header, text="训练曲线", font=self.FONT_HEAD).pack(side="left")
        self._train_curve_legend = ctk.CTkLabel(curve_header, text="", font=self.FONT_BODY, text_color=("gray50", "gray60"))
        self._train_curve_legend.pack(side="right")
        self._train_plot_data = {"step": [], "reward": [], "loss": [], "epsilon": []}
        # 用 tk.Canvas 自绘曲线，填满可用空间
        chart_container = ctk.CTkFrame(curve_panel, fg_color="#0f3460", corner_radius=6)
        chart_container.pack(fill="both", expand=True, padx=PAD, pady=(0, PAD_SM))
        self._train_chart_frame = tk.Frame(chart_container, bg="#0f3460")
        self._train_chart_frame.pack(fill="both", expand=True)
        self._train_canvas = tk.Canvas(
            self._train_chart_frame,
            bg="#0f3460", highlightthickness=0
        )
        self._train_canvas.pack(fill="both", expand=True)
        self._train_canvas.bind("<Configure>", lambda e: self._update_train_chart())
        self._train_status_label = ctk.CTkLabel(curve_panel, text="", font=self.FONT_BODY, text_color=("gray40", "gray70"))
        self._train_status_label.pack(anchor="w", padx=PAD, pady=(0, PAD_SM))
        self._train_log_queue = queue.Queue()

    def _update_train_chart(self):
        d = self._train_plot_data
        c = self._train_canvas
        c.update_idletasks()
        w, h = c.winfo_width(), c.winfo_height()
        if w < 200:
            w = 800
        if h < 150:
            h = 400
        c.delete("all")
        if not d["step"]:
            c.create_text(w // 2, h // 2, text="训练开始后曲线将在此显示", fill="gray60", font=("Consolas", 14))
            return
        # 简单平滑：对 reward / loss / epsilon 做滑动平均，减少抖动感
        def _smooth(vals, min_window: int = 3, max_window: int = 15):
            n = len(vals)
            if n <= 2:
                return vals
            win = max(min_window, min(max_window, n // 5 or 1))
            out = []
            for i in range(n):
                s = max(0, i - win + 1)
                e = i + 1
                out.append(sum(vals[s:e]) / (e - s))
            return out

        # 增加左侧padding，确保标签和数值完整显示
        pad_left, pad_right, pad_top, pad_bottom = 85, 20, 8, 30
        plot_w = w - pad_left - pad_right
        plot_h_total = h - pad_top - pad_bottom
        band_h = (plot_h_total - 2 * 8) // 3
        gap = 8
        colors = ("#4fc3f7", "#81c784", "#ffb74d")
        titles = ("奖励", "Loss", "Epsilon")
        y_labels = ("奖励 (平均)", "Loss", "Epsilon")
        # 曲线使用平滑后的序列
        series_raw = (d["reward"], d["loss"], d["epsilon"])
        series = tuple(_smooth(vals) for vals in series_raw)
        n = len(d["step"])
        if n < 2:
            return
        x0, x1 = pad_left, pad_left + plot_w
        step_min, step_max = d["step"][0], d["step"][-1]

        # 更新图例：显示当前值
        if n > 0:
            last_idx = n - 1
            legend_text = f"奖励: {d['reward'][last_idx]:.1f} | Loss: {d['loss'][last_idx]:.0f} | ε: {d['epsilon'][last_idx]:.3f}"
            self._train_curve_legend.configure(text=legend_text)

        # 横轴：批次（底部一条线 + 标签）
        c.create_line(x0, h - pad_bottom, x1, h - pad_bottom, fill="gray55", width=2)
        c.create_text((x0 + x1) // 2, h - 12, text="批次 (step)", anchor="n", fill="gray80", font=("Consolas", 11, "bold"))

        lw = max(2, min(4, int(2.5 * w / 500)))
        dot_r = max(2, min(5, int(4 * h / 300)))
        for i, (title, y_label, vals) in enumerate(zip(titles, y_labels, series)):
            y0 = pad_top + i * (band_h + gap)
            y1 = y0 + band_h
            # 纵轴标签（左侧，确保完整显示）
            label_x = pad_left - 10
            c.create_text(label_x, (y0 + y1) // 2, text=y_label, anchor="e", fill="gray80", font=("Consolas", 10))
            # 子图边框（更清晰）
            c.create_rectangle(x0, y0, x1, y1, outline="gray50", width=1)
            # 网格线（更柔和）
            for g in range(1, 5):
                gy = y0 + (y1 - y0) * g // 5
                c.create_line(x0, gy, x1, gy, fill="gray40", width=1, dash=(3, 3))
            for g in range(1, 5):
                gx = x0 + (x1 - x0) * g // 5
                c.create_line(gx, y0, gx, y1, fill="gray40", width=1, dash=(3, 3))
            # 数值范围（纵轴刻度，确保不超出边界）
            v_min, v_max = min(vals), max(vals)
            if v_max <= v_min:
                v_max = v_min + 1
            # 格式化数值显示（优化长数值显示，避免过长）
            def fmt_val(v):
                if abs(v) >= 1e9:
                    # B级别：最多显示到小数点后1位，避免过长
                    val_str = f"{v/1e9:.1f}B"
                    # 如果超过8个字符，进一步缩短
                    if len(val_str) > 8:
                        val_str = f"{v/1e9:.0f}B"
                    return val_str
                elif abs(v) >= 1e6:
                    return f"{v/1e6:.1f}M"
                elif abs(v) >= 1e3:
                    return f"{v/1e3:.1f}K"
                return f"{v:.1f}"
            # 数值标签位置：确保不超出左边界，并避免与曲线重叠
            val_x = pad_left - 10
            # 数值标签稍微向内偏移，避免与曲线重叠
            val_y_bottom = y1 - 2
            val_y_top = y0 + 2
            c.create_text(val_x, val_y_bottom, text=fmt_val(v_min), anchor="e", fill="gray65", font=("Consolas", 8))
            c.create_text(val_x, val_y_top, text=fmt_val(v_max), anchor="e", fill="gray65", font=("Consolas", 8))
            # 曲线（更粗，更平滑）
            pts = []
            for j in range(n):
                px = x0 + (x1 - x0) * j / (n - 1)
                py = y1 - (y1 - y0) * (vals[j] - v_min) / (v_max - v_min)
                pts.append((px, py))
            for j in range(len(pts) - 1):
                c.create_line(pts[j][0], pts[j][1], pts[j + 1][0], pts[j + 1][1], fill=colors[i], width=lw, capstyle="round")
            if pts:
                last_x, last_y = pts[-1]
                c.create_oval(last_x - dot_r, last_y - dot_r, last_x + dot_r, last_y + dot_r, fill=colors[i], outline=colors[i], width=1)

        # 横轴刻度：首、中、末批次（确保不被截断）
        for idx, label in enumerate([step_min, (step_min + step_max) // 2, step_max]):
            tx = x0 if idx == 0 else (x1 if idx == 2 else (x0 + x1) // 2)
            # 对于右边界，稍微向左偏移，避免被截断
            if idx == 2:
                tx = min(tx, w - pad_right - 15)
            c.create_text(tx, h - pad_bottom + 5, text=str(label), anchor="n", fill="gray65", font=("Consolas", 9))

    def _build_eval_frame(self, parent):
        ctk.CTkLabel(parent, text="模型评估", font=self.FONT_TITLE, text_color=("#1a1a2e", "#4fc3f7")).pack(anchor="w")
        ctk.CTkLabel(parent, text="加载已训练模型，在仿真中跑若干回合并查看指标。", font=self.FONT_BODY, text_color=("gray20", "gray70")).pack(anchor="w", pady=(0, PAD))
        row0 = ctk.CTkFrame(parent, fg_color="transparent")
        row0.pack(fill="x", pady=(0, PAD))
        ctk.CTkLabel(row0, text="模型文件", font=self.FONT_HEAD).pack(side="left", padx=(0, PAD_SM))
        cps = _list_checkpoints()
        self.eval_checkpoint_combo = ctk.CTkComboBox(row0, values=cps if cps else [""], width=320)
        self.eval_checkpoint_combo.pack(side="left", padx=(0, PAD))
        if cps:
            self.eval_checkpoint_combo.set(cps[0])
        ctk.CTkButton(row0, text="浏览…", font=self.FONT_BODY, width=80, command=self._on_eval_browse).pack(side="left", padx=(0, PAD))
        row1 = ctk.CTkFrame(parent, fg_color="transparent")
        row1.pack(fill="x", pady=PAD_SM)
        ctk.CTkLabel(row1, text="训练配置", font=self.FONT_HEAD).pack(side="left", padx=(0, PAD_SM))
        try:
            from env.config_loader import list_train_configs
            configs = list_train_configs() or ["train.yaml"]
        except Exception:
            configs = ["train.yaml"]
        self.eval_config_combo = ctk.CTkComboBox(row1, values=configs, width=200)
        self.eval_config_combo.pack(side="left", padx=(0, PAD))
        if configs:
            self.eval_config_combo.set(configs[0])
        # 评估Preset，与训练preset同步语义
        ctk.CTkLabel(row1, text="Preset", font=self.FONT_HEAD).pack(side="left", padx=(PAD, PAD_SM))
        self.eval_preset_combo = ctk.CTkComboBox(row1, values=["无", "十字-常规流量", "十字-高峰", "T型-常规流量"], width=140,
                                                command=self._on_eval_preset_change)
        self.eval_preset_combo.pack(side="left", padx=(0, PAD_SM))
        self.eval_preset_combo.set("无")
        ctk.CTkLabel(row1, text="Episode 数", font=self.FONT_HEAD).pack(side="left", padx=(PAD, PAD_SM))
        self.eval_n_entry = ctk.CTkEntry(row1, width=60, placeholder_text="10")
        self.eval_n_entry.insert(0, "10")
        self.eval_n_entry.pack(side="left", padx=(0, PAD))
        self.eval_start_btn = ctk.CTkButton(row1, text="开始评估", font=self.FONT_BODY, width=100, fg_color="#2e7d32", hover_color="#1b5e20", command=self._on_eval_start)
        self.eval_start_btn.pack(side="left", padx=(PAD, PAD_SM))
        self.eval_stop_btn = ctk.CTkButton(row1, text="停止", font=self.FONT_BODY, width=70, fg_color="#c62828", hover_color="#b71c1c", state="disabled", command=self._on_eval_stop)
        self.eval_stop_btn.pack(side="left", padx=(0, PAD))
        # 评估图表：每个 episode 的奖励与平均延误
        chart_panel = ctk.CTkFrame(parent, fg_color=("gray95", "#1a2744"), corner_radius=8)
        chart_panel.pack(fill="both", expand=True, pady=(PAD_SM, PAD_SM))
        chart_header = ctk.CTkFrame(chart_panel, fg_color="transparent")
        chart_header.pack(fill="x", padx=PAD, pady=(PAD_SM, 4))
        ctk.CTkLabel(chart_header, text="评估曲线", font=self.FONT_HEAD).pack(side="left")
        self._eval_curve_legend = ctk.CTkLabel(chart_header, text="", font=self.FONT_BODY, text_color=("gray50", "gray60"))
        self._eval_curve_legend.pack(side="right")
        self._eval_plot_data = {"ep": [], "reward": [], "motor_delay": [], "non_motor_delay": []}
        chart_container = ctk.CTkFrame(chart_panel, fg_color="#0f3460", corner_radius=6)
        chart_container.pack(fill="both", expand=True, padx=PAD, pady=(0, PAD_SM))
        import tkinter as tk
        self._eval_chart_frame = tk.Frame(chart_container, bg="#0f3460")
        self._eval_chart_frame.pack(side="left", fill="both", expand=True)
        self._eval_canvas = tk.Canvas(self._eval_chart_frame, bg="#0f3460", highlightthickness=0)
        self._eval_canvas.pack(fill="both", expand=True)
        self._eval_canvas.bind("<Configure>", lambda e: self._update_eval_chart())

        # 相位使用分布小柱状图（DQN vs 基线）
        phase_panel = ctk.CTkFrame(chart_container, fg_color="transparent", width=220)
        phase_panel.pack(side="right", fill="y", padx=(PAD_SM, PAD_SM), pady=(PAD_SM, PAD_SM))
        ctk.CTkLabel(phase_panel, text="相位使用分布", font=self.FONT_HEAD).pack(anchor="w")
        self._phase_canvas = tk.Canvas(phase_panel, bg="#0f3460", width=200, height=140, highlightthickness=0)
        self._phase_canvas.pack(fill="both", expand=True, pady=(4, 0))
        self._phase_canvas.bind("<Configure>", lambda e: self._update_phase_chart())
        self._eval_phase_counts = []
        self._eval_phase_counts_baseline = []
        self._eval_phase_names = []  # 保存评估的相位名称

        ctk.CTkLabel(parent, text="日志与结果", font=self.FONT_HEAD).pack(anchor="w", pady=(PAD, 4))
        self.eval_log = ctk.CTkTextbox(parent, font=self.FONT_MONO, height=140, corner_radius=8, fg_color=("#e8e8e8", "#0f3460"))
        self.eval_log.pack(fill="x", pady=(0, PAD_SM))
        self.eval_result_label = ctk.CTkLabel(parent, text="", font=self.FONT_BODY, text_color="#43a047")
        self.eval_result_label.pack(anchor="w")
        self._eval_log_queue = queue.Queue()

    def _build_detect_frame(self, parent):
        ctk.CTkLabel(parent, text="实时检测与动态调灯", font=self.FONT_TITLE, text_color=("#1a1a2e", "#4fc3f7")).pack(anchor="w")
        desc_text = (
            "选择视频或摄像头，系统通过 YOLO/背景减除检测各方向车流，"
            "然后由训练好的 DQN（深度Q网络）智能分析当前交通状态，"
            "输出最优相位建议，实现动态信号灯优化。"
        )
        ctk.CTkLabel(parent, text=desc_text, font=self.FONT_BODY, text_color=("gray20", "gray70"), wraplength=900, justify="left").pack(anchor="w", pady=(0, PAD))
        # 顶部控制区域拆成两行，避免按钮被挤出屏幕
        top1 = ctk.CTkFrame(parent, fg_color="transparent")
        top1.pack(fill="x", pady=(0, PAD_SM))
        ctk.CTkLabel(top1, text="性能模式", font=self.FONT_HEAD).pack(side="left", padx=(0, PAD_SM))
        self.detect_resource_combo = ctk.CTkComboBox(top1, values=["自动", "省电", "平衡", "高性能"], width=100, command=lambda v: setattr(self, "_resource_mode", v))
        self.detect_resource_combo.pack(side="left", padx=(0, PAD))
        self.detect_resource_combo.set("自动")
        ctk.CTkLabel(top1, text="检测方法", font=self.FONT_HEAD).pack(side="left", padx=(PAD, PAD_SM))
        detect_methods = ["改进背景减除", "YOLO检测"]
        self.detect_method_combo = ctk.CTkComboBox(top1, values=detect_methods, width=120)
        self.detect_method_combo.pack(side="left", padx=(0, PAD))
        self.detect_method_combo.set(detect_methods[0])  # 确保使用列表中的值
        ctk.CTkLabel(top1, text="输入源", font=self.FONT_HEAD).pack(side="left", padx=(PAD, PAD_SM))
        self.detect_source_btn = ctk.CTkSegmentedButton(top1, values=["摄像头", "视频文件"], font=self.FONT_BODY, command=self._on_detect_source_change)
        self.detect_source_btn.pack(side="left", padx=(0, PAD))
        self.detect_source_btn.set("摄像头")
        self._detect_source = "camera"
        self.detect_video_entry = ctk.CTkEntry(top1, width=260, placeholder_text="选择视频文件路径")
        self.detect_video_entry.pack(side="left", padx=(0, PAD_SM), fill="x", expand=True)
        ctk.CTkButton(top1, text="选择视频…", font=self.FONT_BODY, width=90, command=self._on_detect_browse).pack(side="left", padx=(0, PAD))

        top2 = ctk.CTkFrame(parent, fg_color="transparent")
        top2.pack(fill="x", pady=(0, PAD))
        # 信号灯模型（DQN checkpoint）
        ctk.CTkLabel(top2, text="信号灯模型", font=self.FONT_HEAD).pack(side="left", padx=(0, PAD_SM))
        cps = _list_checkpoints()
        self.detect_model_combo = ctk.CTkComboBox(top2, values=cps if cps else [""], width=220)
        self.detect_model_combo.pack(side="left", padx=(0, PAD))
        if cps:
            self.detect_model_combo.set(cps[0])
        # YOLO 模型（可选）：不选则使用默认 yolov8n.pt
        ctk.CTkLabel(top2, text="YOLO模型", font=self.FONT_HEAD).pack(side="left", padx=(PAD, PAD_SM))
        # 默认从 checkpoints/ 中挑选包含 "yolo" 关键字的文件作为候选
        yolo_candidates = [cp for cp in cps if "yolo" in cp.lower()] if cps else []
        if not yolo_candidates and cps:
            yolo_candidates = cps
        self.yolo_model_combo = ctk.CTkComboBox(
            top2,
            values=yolo_candidates if yolo_candidates else [""],
            width=220
        )
        self.yolo_model_combo.pack(side="left", padx=(0, PAD_SM))
        if yolo_candidates:
            self.yolo_model_combo.set(yolo_candidates[0])
        ctk.CTkButton(top2, text="选择YOLO…", font=self.FONT_BODY, width=90, command=self._on_yolo_browse).pack(side="left", padx=(0, PAD))
        # 开始 / 停止 按钮放在第二行右侧，避免被挤出
        self.detect_start_btn = ctk.CTkButton(top2, text="开始检测", font=self.FONT_BODY, width=90, fg_color="#2e7d32", hover_color="#1b5e20", command=self._on_detect_start)
        self.detect_start_btn.pack(side="left", padx=(PAD, PAD_SM))
        self.detect_stop_btn = ctk.CTkButton(top2, text="停止", font=self.FONT_BODY, width=70, fg_color="#c62828", hover_color="#b71c1c", state="disabled", command=self._on_detect_stop)
        self.detect_stop_btn.pack(side="left", padx=(0, PAD))

        content = ctk.CTkFrame(parent, fg_color="transparent")
        content.pack(fill="both", expand=True, pady=(PAD, 0))
        left = ctk.CTkFrame(content, fg_color="transparent")
        left.pack(side="left", fill="both", expand=True, padx=(0, PAD))
        ctk.CTkLabel(left, text="画面（区域检测 + 建议相位）", font=self.FONT_HEAD).pack(anchor="w", pady=(0, 4))
        self.detect_canvas = ctk.CTkFrame(left, fg_color=("#c8c8c8", "#0f3460"), corner_radius=10)
        self.detect_canvas.pack(fill="both", expand=True)
        import tkinter as tk
        self._canvas_inner = tk.Canvas(self.detect_canvas, bg="#0f3460", highlightthickness=0)
        self._canvas_inner.pack(fill="both", expand=True, padx=2, pady=2)  # 添加小边距，避免贴边
        # 绑定Configure事件，确保画布尺寸变化时重新绘制
        self._canvas_inner.bind("<Configure>", self._on_canvas_configure)
        # CTkFrame 不支持 padding 参数，内边距通过子控件 pack(padx=, pady=) 实现
        right = ctk.CTkFrame(content, width=260, fg_color=("#e8e8e8", "#16213e"), corner_radius=12)
        right.pack(side="right", fill="y", padx=(PAD, 0), pady=0)
        ctk.CTkLabel(right, text="当前建议相位", font=self.FONT_HEAD).pack(anchor="w", padx=PAD, pady=(PAD, 0))
        self.detect_phase_label = ctk.CTkLabel(right, text="等待检测...", font=self.FONT_TITLE, text_color="#4fc3f7")
        self.detect_phase_label.pack(anchor="w", padx=PAD, pady=(PAD_SM, PAD))
        
        # DQN智能决策说明区域
        dqn_frame = ctk.CTkFrame(right, fg_color=("#e0f2f1", "#1a3a3a"), corner_radius=8)
        dqn_frame.pack(fill="x", padx=PAD, pady=(PAD, PAD_SM))
        ctk.CTkLabel(dqn_frame, text="DQN智能决策", font=self.FONT_HEAD, text_color=("#00695c", "#4fc3f7")).pack(anchor="w", padx=PAD_SM, pady=(PAD_SM, 2))
        dqn_desc = (
            "1️⃣ 检测各方向车流\n"
            "2️⃣ 构建状态向量\n"
            "3️⃣ DQN网络推理\n"
            "4️⃣ 输出最优相位"
        )
        ctk.CTkLabel(dqn_frame, text=dqn_desc, font=ctk.CTkFont(family="Microsoft YaHei UI", size=10), 
                    text_color=("gray30", "gray80"), justify="left", wraplength=220).pack(anchor="w", padx=PAD_SM, pady=(0, PAD_SM))
        
        # 已隐藏：用户要求不显示各方向检测数和总检测数
        # ctk.CTkLabel(right, text="各方向检测数", font=self.FONT_HEAD).pack(anchor="w", padx=PAD, pady=(PAD, 4))
        # self.detect_counts_label = ctk.CTkLabel(right, text="北: 0  南: 0  东: 0  西: 0", font=self.FONT_BODY)
        # self.detect_counts_label.pack(anchor="w", padx=PAD)
        # ctk.CTkLabel(right, text="总检测数", font=self.FONT_HEAD).pack(anchor="w", padx=PAD, pady=(PAD, 4))
        # self.detect_total_label = ctk.CTkLabel(right, text="0", font=("Consolas", 16, "bold"), text_color="#81c784")
        # self.detect_total_label.pack(anchor="w", padx=PAD)
        # 保留变量以避免后续代码报错（但不再显示）
        self.detect_counts_label = ctk.CTkLabel(right, text="", font=self.FONT_BODY)
        self.detect_total_label = ctk.CTkLabel(right, text="", font=self.FONT_BODY)
        # 添加检测状态显示
        ctk.CTkLabel(right, text="检测状态", font=self.FONT_HEAD).pack(anchor="w", padx=PAD, pady=(PAD, 4))
        self.detect_status_label = ctk.CTkLabel(right, text="未开始", font=self.FONT_BODY, text_color=("gray50", "gray70"))
        self.detect_status_label.pack(anchor="w", padx=PAD)
        
        ctk.CTkLabel(right, text="检测分类", font=self.FONT_HEAD).pack(anchor="w", padx=PAD, pady=(PAD, 4))
        self.detect_classes_label = ctk.CTkLabel(right, text="等待检测...", font=self.FONT_BODY, text_color=("gray50", "gray70"), justify="left", wraplength=230)
        self.detect_classes_label.pack(anchor="w", padx=PAD)

        # 检测阶段的相位使用分布（实时）
        ctk.CTkLabel(right, text="相位使用分布（实时）", font=self.FONT_HEAD).pack(anchor="w", padx=PAD, pady=(PAD, 4))
        import tkinter as tk
        self._detect_phase_canvas = tk.Canvas(right, bg="#0f3460", width=220, height=120, highlightthickness=0)
        self._detect_phase_canvas.pack(fill="x", padx=PAD, pady=(0, PAD_SM))
        self._detect_phase_counts = []
        self._detect_phase_names = []  # 保存相位名称，用于柱状图标签
        self._update_detect_phase_chart()
        
        ctk.CTkLabel(right, text="系统说明", font=self.FONT_HEAD).pack(anchor="w", padx=PAD, pady=(PAD, 4))
        system_desc = (
            "【检测阶段】\n"
            "• 彩色框：检测到的目标（车辆/行人/非机动车）\n"
            "• 画面顶部：当前建议相位\n\n"
            "【DQN决策流程】\n"
            "• 实时检测各方向车流密度\n"
            "• 将检测结果转换为状态向量（排队、延误、相位等）\n"
            "• DQN深度Q网络根据历史训练经验，评估每个相位的长期收益\n"
            "• 输出最优相位建议，最小化整体延误和排队\n\n"
            "【核心优势】\n"
            "• 基于强化学习，自适应不同交通场景\n"
            "• 考虑长期收益，而非仅当前时刻\n"
            "• 机非混行场景优化，兼顾机动车与非机动车"
        )
        ctk.CTkLabel(right, text=system_desc, font=ctk.CTkFont(family="Microsoft YaHei UI", size=10), 
                    text_color=("gray40", "gray70"), justify="left", wraplength=230).pack(anchor="w", padx=PAD, pady=(0, PAD))

    def _on_detect_source_change(self, value):
        self._detect_source = "camera" if value == "摄像头" else "video"
    
    def _on_canvas_configure(self, event=None):
        """画布尺寸变化时，如果有图片则重新绘制（填满画布）"""
        if hasattr(self, '_photo') and self._photo and hasattr(self, '_last_frame_img'):
            # 重新缩放并显示最后一帧
            cw = self._canvas_inner.winfo_width()
            ch = self._canvas_inner.winfo_height()
            if cw > 1 and ch > 1 and Image is not None and self._last_frame_img is not None:
                img = self._last_frame_img
                img_w, img_h = img.size
                if img_w > 0 and img_h > 0:
                    scale_w = cw / img_w
                    scale_h = ch / img_h
                    scale = max(scale_w, scale_h)  # 填满画布
                    new_w = int(img_w * scale)
                    new_h = int(img_h * scale)
                    # 高质量缩放（兼容不同PIL版本）
                    try:
                        img_resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    except AttributeError:
                        img_resized = img.resize((new_w, new_h), Image.LANCZOS)
                    self._photo = ImageTk.PhotoImage(img_resized)
                    self._canvas_inner.delete("all")
                    self._canvas_inner.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")

    def _build_about_frame(self, parent):
        # 外层可滚动区域，内容居中
        main = ctk.CTkScrollableFrame(parent, fg_color="transparent")
        main.pack(fill="both", expand=True, padx=24, pady=20)
        content_w = 680  # 内容区宽度，便于居中换行

        def add_title(txt, font=None):
            f = font or self.FONT_TITLE
            lbl = ctk.CTkLabel(main, text=txt, font=f, text_color=("#1a1a2e", "#4fc3f7"))
            lbl.pack(anchor="center", pady=(0, 4))

        def add_section(title_txt, body_txt):
            ctk.CTkLabel(main, text=title_txt, font=self.FONT_HEAD, text_color=("#333", "#81c784")).pack(anchor="center", pady=(20, 6))
            lbl = ctk.CTkLabel(main, text=body_txt, font=self.FONT_BODY, justify="center", wraplength=content_w)
            lbl.pack(anchor="center", fill="x", padx=20, pady=(0, 4))

        # 主标题
        add_title("关于本系统", self.FONT_TITLE)
        add_title("基于深度学习(DQN)的城区次干道路口「机非混行」动态信号灯优化系统", ctk.CTkFont(family="Microsoft YaHei UI", size=13))
        ctk.CTkLabel(main, text="", height=8).pack()

        # 系统简介
        add_section("系统简介", "本系统面向城区次干道机非混行路口，采用深度强化学习（DQN）对信号相位进行优化。通过仿真或实时检测获取各方向车流状态，由训练好的 DQN 网络输出当前最优相位建议，从而降低机动车与非机动车延误与排队，提升路口通行效率。")

        # 功能模块
        add_section("功能模块", "• 训练：选择 config 下训练配置（如 train.yaml），点击「开始训练」。支持断点续训、周期评估与早停，日志与进度在页面内实时查看。\n\n• 评估：选择已训练模型与配置、Episode 数后运行评估。可查看平均奖励、机动车/非机动车排队与延误曲线，以及 DQN 与基线策略的相位使用分布对比。\n\n• 实时检测与调灯：选择视频文件或摄像头，并选择已训练模型。系统对画面分区域进行 YOLO 或背景减除检测，将车流密度转为状态后经 DQN 推理给出建议相位，界面实时显示当前相位与相位使用分布。")

        # 技术栈
        add_section("技术栈", "Python · PyTorch（DQN/Double DQN）· CustomTkinter 界面 · OpenCV（视频/检测）· Ultralytics YOLO（可选）· 仿真环境与路口配置（config/intersection）")

        # 配置与文档
        add_section("配置与文档", "• 训练与路口配置：config/（如 train.yaml、train_short.yaml）；路口拓扑与相位在 config/intersection/（如 cross_4arm.yaml）。\n\n• 模型与检查点：训练生成的 .pt 文件保存在 checkpoints/，评估与检测时选择对应 checkpoint。\n\n• 真实信号机对接说明与接口文档见 interface/README.md。")

        # 底部说明
        ctk.CTkLabel(main, text="—", font=self.FONT_BODY, text_color=("gray60", "gray50")).pack(anchor="center", pady=(16, 8))
        ctk.CTkLabel(main, text="使用前请确保已安装依赖（见 requirements.txt），并按要求准备路口配置与训练数据。", font=ctk.CTkFont(size=11), justify="center", wraplength=content_w, text_color=("gray50", "gray60")).pack(anchor="center", padx=20, pady=(0, 24))

    def _on_train_start(self):
        cfg = self.train_config_combo.get().strip()
        if not cfg:
            messagebox.showwarning("提示", "请选择训练配置。")
            return
        config_path = _config_path(cfg)
        if not os.path.isfile(os.path.join(PROJECT_ROOT, config_path)):
            messagebox.showerror("错误", f"配置文件不存在: {config_path}")
            return
        self._train_stop.clear()
        self._train_log_queue = queue.Queue()
        self._resource_mode = self.resource_combo.get().strip()
        self.train_start_btn.configure(state="disabled")
        self.train_stop_btn.configure(state="normal")
        self.train_progress.set(0)
        self.train_progress_label.configure(text="0 / 0")
        self._train_metrics_label.configure(text="")
        self._train_plot_data = {"step": [], "reward": [], "loss": [], "epsilon": []}
        self._train_status_label.configure(text="")
        self._train_curve_legend.configure(text="")
        self._update_train_chart()

        def progress_cb(current: int, total: int):
            self._train_log_queue.put(("progress", current, total))

        _mode_map = {"自动": "auto", "省电": "low", "平衡": "medium", "高性能": "high"}
        mode_override = _mode_map.get(self._resource_mode, "auto")

        def run():
            from gui.train_runner import run_training
            run_training(config_path, self._train_log_queue, self._train_stop, progress_cb, mode_override=mode_override)

        self._train_thread = threading.Thread(target=run, daemon=True)
        self._train_thread.start()

    def _on_train_stop(self):
        self._train_stop.set()
        self.train_stop_btn.configure(state="disabled")

    def _on_train_preset_change(self, value: str):
        """根据预设场景选择训练配置文件。"""
        preset = (value or "").strip()
        mapping = {
            "十字-常规流量": "train.yaml",
            "十字-高峰": "train_cross_peak.yaml",
            "T型-常规流量": "train_t_shape.yaml",
        }
        cfg = mapping.get(preset)
        if cfg:
            try:
                # 若存在则切换配置下拉
                values = list(self.train_config_combo.cget("values"))
                if cfg in values:
                    self.train_config_combo.set(cfg)
            except Exception:
                pass

    def _poll_train_queue(self):
        try:
            while True:
                msg = self._train_log_queue.get_nowait()
                if isinstance(msg, tuple) and len(msg) == 3 and msg[0] == "progress":
                    _, current, total = msg
                    if total and total > 0:
                        self.train_progress.set(current / total)
                        self.train_progress_label.configure(text=f"{current} / {total}")
                elif isinstance(msg, tuple) and len(msg) == 5 and msg[0] == "plot":
                    _, step, reward, loss, eps = msg
                    self._train_plot_data["step"].append(step)
                    self._train_plot_data["reward"].append(reward)
                    self._train_plot_data["loss"].append(loss)
                    self._train_plot_data["epsilon"].append(eps)
                    self._update_train_chart()
                elif isinstance(msg, tuple) and len(msg) == 3 and msg[0] == "eval":
                    _, step, metrics = msg
                    # 在指标栏展示更“可解释”的评估结果（更能反映训练是否真的变好）
                    try:
                        mr = float(metrics.get("mean_reward", 0.0))
                        mq = float(metrics.get("motor_queue_per_step", 0.0))
                        nq = float(metrics.get("non_motor_queue_per_step", 0.0))
                        md = float(metrics.get("motor_delay_per_step", 0.0))
                        nd = float(metrics.get("non_motor_delay_per_step", 0.0))
                        self._train_metrics_label.configure(
                            text=f"评估@{int(step)} | 奖励: {mr:.1f} | 队列: {mq:.1f}/{nq:.1f} | 延误: {md:.1f}/{nd:.1f}"
                        )
                    except Exception:
                        pass
                elif isinstance(msg, str):
                    self._train_status_label.configure(text=msg)
                    # 从日志行解析 step/reward_avg/loss/epsilon，确保曲线有数据
                    m = re.search(r"step\s+(\d+).*?reward_avg\s+([-\d.]+).*?loss\s+([-\d.]+).*?epsilon\s+([-\d.]+)", msg, re.I | re.S)
                    if m:
                        step, reward, loss, eps = int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
                        if not self._train_plot_data["step"] or self._train_plot_data["step"][-1] != step:
                            self._train_plot_data["step"].append(step)
                            self._train_plot_data["reward"].append(reward)
                            self._train_plot_data["loss"].append(loss)
                            self._train_plot_data["epsilon"].append(eps)
                            self._update_train_chart()
                            # 更新进度栏旁的指标
                            self._train_metrics_label.configure(text=f"奖励: {reward:.1f} | Loss: {loss:.0f} | ε: {eps:.3f}")
        except queue.Empty:
            pass
        if self._train_thread is not None and not self._train_thread.is_alive():
            self._train_thread = None
            self.train_start_btn.configure(state="normal")
            self.train_stop_btn.configure(state="disabled")
        self.root.after(200, self._poll_train_queue)

    def _on_eval_browse(self):
        path = filedialog.askopenfilename(
            initialdir=os.path.join(PROJECT_ROOT, "checkpoints"),
            title="选择模型文件",
            filetypes=[("PyTorch 模型", "*.pt"), ("所有文件", "*.*")]
        )
        if path:
            rel = os.path.relpath(path, PROJECT_ROOT) if path.startswith(PROJECT_ROOT) else path
            self.eval_checkpoint_combo.set(rel)

    def _on_eval_start(self):
        cp = self.eval_checkpoint_combo.get().strip()
        if not cp:
            messagebox.showwarning("提示", "请选择或输入模型文件路径。")
            return
        full = os.path.join(PROJECT_ROOT, cp) if not os.path.isabs(cp) else cp
        if not os.path.isfile(full):
            messagebox.showerror("错误", f"文件不存在: {cp}")
            return
        try:
            n = int(self.eval_n_entry.get().strip() or "10")
        except ValueError:
            n = 10
        cfg = self.eval_config_combo.get().strip() or "train.yaml"
        config_path = _config_path(cfg)
        self._eval_stop.clear()
        self._eval_log_queue = queue.Queue()
        self.eval_start_btn.configure(state="disabled")
        self.eval_stop_btn.configure(state="normal")
        self.eval_result_label.configure(text="")
        self.eval_log.delete("1.0", "end")

        def run():
            from gui.eval_runner import run_evaluation
            run_evaluation(full, config_path, n, 123, self._eval_log_queue, self._eval_stop)

        self._eval_thread = threading.Thread(target=run, daemon=True)
        self._eval_thread.start()

    def _on_eval_stop(self):
        self._eval_stop.set()
        self.eval_stop_btn.configure(state="disabled")

    def _on_eval_preset_change(self, value: str):
        """根据预设场景选择评估时使用的训练配置。"""
        preset = (value or "").strip()
        mapping = {
            "十字-常规流量": "train.yaml",
            "十字-高峰": "train_cross_peak.yaml",
            "T型-常规流量": "train_t_shape.yaml",
        }
        cfg = mapping.get(preset)
        if cfg:
            try:
                values = list(self.eval_config_combo.cget("values"))
                if cfg in values:
                    self.eval_config_combo.set(cfg)
            except Exception:
                pass

    def _update_eval_chart(self):
        """根据 self._eval_plot_data 绘制评估曲线（每个 episode 的奖励与平均延误）。"""
        d = self._eval_plot_data
        c = self._eval_canvas
        c.update_idletasks()
        w, h = c.winfo_width(), c.winfo_height()
        if w < 200:
            w = 800
        if h < 140:
            h = 300
        c.delete("all")
        if not d["ep"]:
            c.create_text(w // 2, h // 2, text="评估开始后，episode 曲线将在此显示", fill="gray60", font=("Consolas", 12))
            return
        # 对评估结果做简单平滑，减少锯齿感
        def _smooth(vals, min_window: int = 3, max_window: int = 11):
            n = len(vals)
            if n <= 2:
                return vals
            win = max(min_window, min(max_window, n // 5 or 1))
            out = []
            for i in range(n):
                s = max(0, i - win + 1)
                e = i + 1
                out.append(sum(vals[s:e]) / (e - s))
            return out

        reward_series = _smooth(d["reward"])
        motor_delay_series = _smooth(d["motor_delay"])
        non_motor_delay_series = _smooth(d["non_motor_delay"])

        pad_left, pad_right, pad_top, pad_bottom = 70, 20, 10, 26
        plot_w = w - pad_left - pad_right
        plot_h_total = h - pad_top - pad_bottom
        band_h = (plot_h_total - 2 * 8) // 3
        gap = 8
        x0, x1 = pad_left, pad_left + plot_w
        ep_min, ep_max = d["ep"][0], d["ep"][-1]
        n = len(d["ep"])
        if n < 2:
            return

        # 更新图例：显示最新 episode 指标
        last = n - 1
        legend = (
            f"Episode {d['ep'][last]} | 奖励: {d['reward'][last]:.1f} | "
            f"机延误: {d['motor_delay'][last]:.2f} | 非机延误: {d['non_motor_delay'][last]:.2f}"
        )
        self._eval_curve_legend.configure(text=legend)

        def draw_band(idx, vals, color, y_label):
            y0 = pad_top + idx * (band_h + gap)
            y1 = y0 + band_h
            c.create_rectangle(x0, y0, x1, y1, outline="gray50", width=1)
            c.create_text(pad_left - 8, (y0 + y1) // 2, text=y_label, anchor="e", fill="gray80", font=("Consolas", 10))
            v_min, v_max = min(vals), max(vals)
            if v_max <= v_min:
                v_max = v_min + 1.0
            # 网格线
            for g in range(1, 5):
                gy = y0 + (y1 - y0) * g // 5
                c.create_line(x0, gy, x1, gy, fill="gray40", width=1, dash=(3, 3))
            # 曲线
            pts = []
            for i in range(n):
                px = x0 + (x1 - x0) * (d["ep"][i] - ep_min) / max(ep_max - ep_min, 1)
                py = y1 - (y1 - y0) * (vals[i] - v_min) / (v_max - v_min)
                pts.append((px, py))
            for i in range(len(pts) - 1):
                c.create_line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], fill=color, width=2, capstyle="round")
            if pts:
                x_last, y_last = pts[-1]
                r = 3
                c.create_oval(x_last - r, y_last - r, x_last + r, y_last + r, fill=color, outline=color)
            # 数值范围文字
            c.create_text(pad_left - 8, y1 - 2, text=f"{v_min:.1f}", anchor="e", fill="gray65", font=("Consolas", 8))
            c.create_text(pad_left - 8, y0 + 2, text=f"{v_max:.1f}", anchor="e", fill="gray65", font=("Consolas", 8))

        draw_band(0, reward_series, "#4fc3f7", "奖励")
        draw_band(1, motor_delay_series, "#ffb74d", "机平均延误/步")
        draw_band(2, non_motor_delay_series, "#81c784", "非机平均延误/步")
        # 横轴：episode
        c.create_line(x0, h - pad_bottom, x1, h - pad_bottom, fill="gray55", width=2)
        c.create_text((x0 + x1) // 2, h - 14, text="Episode", anchor="n", fill="gray80", font=("Consolas", 11, "bold"))
        for idx, label in enumerate([ep_min, (ep_min + ep_max) // 2, ep_max]):
            tx = x0 if idx == 0 else (x1 if idx == 2 else (x0 + x1) // 2)
            if idx == 2:
                tx = min(tx, w - pad_right - 15)
            c.create_text(tx, h - pad_bottom + 4, text=str(label), anchor="n", fill="gray65", font=("Consolas", 9))

    def _update_phase_chart(self):
        """绘制相位使用分布柱状图（DQN vs 基线）。"""
        if not hasattr(self, "_phase_canvas"):
            return
        c = self._phase_canvas
        c.update_idletasks()
        w, h = c.winfo_width(), c.winfo_height()
        if w < 120 or h < 80:
            w, h = 200, 120
        c.delete("all")
        dqn = getattr(self, "_eval_phase_counts", []) or []
        base = getattr(self, "_eval_phase_counts_baseline", []) or []
        if not dqn and not base:
            c.create_text(w // 2, h // 2, text="评估完成后显示相位使用分布", fill="gray70", font=("Consolas", 9))
            return
        n = max(len(dqn), len(base))
        if n == 0:
            return
        # 对齐长度
        if len(dqn) < n:
            dqn = dqn + [0] * (n - len(dqn))
        if len(base) < n:
            base = base + [0] * (n - len(base))
        max_val = max(max(dqn), max(base), 1)
        pad_left, pad_right, pad_top, pad_bottom = 20, 10, 10, 25
        chart_h = h - pad_top - pad_bottom
        x0, x1 = pad_left, w - pad_right
        bar_w = (x1 - x0) / max(n, 1)
        phase_names = getattr(self, "_eval_phase_names", []) or []
        for i in range(n):
            cx = x0 + bar_w * (i + 0.5)
            # DQN 柱
            h_dqn = (dqn[i] / max_val) * chart_h
            c.create_rectangle(cx - bar_w * 0.25, h - pad_bottom,
                               cx - 2, h - pad_bottom - h_dqn,
                               fill="#4fc3f7", outline="")
            # 基线柱
            h_base = (base[i] / max_val) * chart_h
            c.create_rectangle(cx + 2, h - pad_bottom,
                               cx + bar_w * 0.25, h - pad_bottom - h_base,
                               fill="#9e9e9e", outline="")
            # 显示相位名称（如果有），否则显示序号
            if i < len(phase_names) and phase_names[i]:
                # 简化相位名称：提取方向部分
                phase_label = str(phase_names[i])
                if "直行" in phase_label:
                    phase_label = phase_label.replace("直行", "")
                elif "左转" in phase_label:
                    phase_label = phase_label.replace("左转", "左")
                elif "右转" in phase_label:
                    phase_label = phase_label.replace("右转", "右")
                # 限制长度，避免显示过长（最多3个字符）
                if len(phase_label) > 3:
                    phase_label = phase_label[:3]
                # 分两行显示：相位名称在上，使用次数在下
                c.create_text(cx, h - pad_bottom + 2, text=phase_label, fill="gray90", 
                             font=("Microsoft YaHei UI", 7), anchor="n")
                c.create_text(cx, h - pad_bottom + 14, text=f"{dqn[i]}/{base[i]}", fill="gray85", 
                             font=("Consolas", 7), anchor="n")
            else:
                # 没有相位名称时，显示序号和使用次数
                c.create_text(cx, h - pad_bottom + 2, text=f"P{i}", fill="gray90", 
                             font=("Consolas", 7), anchor="n")
                c.create_text(cx, h - pad_bottom + 14, text=f"{dqn[i]}/{base[i]}", fill="gray85", 
                             font=("Consolas", 7), anchor="n")
        # 简单图例
        c.create_rectangle(pad_left, pad_top - 4, pad_left + 8, pad_top + 4, fill="#4fc3f7", outline="")
        c.create_text(pad_left + 12, pad_top, text="DQN", anchor="w", fill="gray90", font=("Consolas", 8))
        c.create_rectangle(pad_left + 50, pad_top - 4, pad_left + 58, pad_top + 4, fill="#9e9e9e", outline="")
        c.create_text(pad_left + 62, pad_top, text="基线", anchor="w", fill="gray90", font=("Consolas", 8))

    def _update_detect_phase_chart(self):
        """绘制检测会话内的相位使用分布（仅 DQN）。"""
        c = self._detect_phase_canvas
        c.update_idletasks()
        w, h = c.winfo_width(), c.winfo_height()
        if w < 120 or h < 80:
            w, h = 220, 120
        c.delete("all")
        counts = getattr(self, "_detect_phase_counts", []) or []
        if not counts:
            c.create_text(w // 2, h // 2, text="检测开始后显示相位使用分布", fill="gray70", font=("Consolas", 9))
            return
        n = len(counts)
        max_val = max(counts) or 1
        pad_left, pad_right, pad_top, pad_bottom = 20, 10, 10, 25
        chart_h = h - pad_top - pad_bottom
        x0, x1 = pad_left, w - pad_right
        bar_w = (x1 - x0) / max(n, 1)
        phase_names = getattr(self, "_detect_phase_names", []) or []
        for i in range(n):
            cx = x0 + bar_w * (i + 0.5)
            # 按比例高度，最小 2 像素便于实时看到柱条
            h_bar = max(2, (counts[i] / max_val) * chart_h) if max_val > 0 else 2
            c.create_rectangle(cx - bar_w * 0.3, h - pad_bottom,
                               cx + bar_w * 0.3, h - pad_bottom - h_bar,
                               fill="#4fc3f7", outline="")
            # 显示相位名称（如果有），否则显示序号
            if i < len(phase_names) and phase_names[i]:
                # 简化相位名称：提取方向部分，如"东西直行"->"东西"，"南北左转"->"南北左"
                phase_label = str(phase_names[i])
                # 提取方向：东西/南北 + 动作（直行/左转/右转）
                if "直行" in phase_label:
                    phase_label = phase_label.replace("直行", "")
                elif "左转" in phase_label:
                    phase_label = phase_label.replace("左转", "左")
                elif "右转" in phase_label:
                    phase_label = phase_label.replace("右转", "右")
                # 限制长度，避免显示过长（最多3个字符）
                if len(phase_label) > 3:
                    phase_label = phase_label[:3]
                # 分两行显示：相位名称在上，使用次数在下
                c.create_text(cx, h - pad_bottom + 2, text=phase_label, fill="gray90", 
                             font=("Microsoft YaHei UI", 7), anchor="n")
                c.create_text(cx, h - pad_bottom + 14, text=str(counts[i]), fill="gray85", 
                             font=("Consolas", 7), anchor="n")
            else:
                # 没有相位名称时，显示序号和使用次数
                c.create_text(cx, h - pad_bottom + 2, text=f"P{i}", fill="gray90", 
                             font=("Consolas", 7), anchor="n")
                c.create_text(cx, h - pad_bottom + 14, text=str(counts[i]), fill="gray85", 
                             font=("Consolas", 7), anchor="n")

    def _poll_eval_queue(self):
        try:
            while True:
                msg = self._eval_log_queue.get_nowait()
                if isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "__result__":
                    _, res = msg
                    txt = (
                        f"Episodes: {res['episodes']}  |  总步数: {res['total_steps']}\n"
                        f"[DQN] 平均奖励: {res['mean_reward']:.2f}  |  "
                        f"机排队(每步): {res['mean_motor_queue']:.2f}  |  非机: {res['mean_non_motor_queue']:.2f}\n"
                        f"[DQN] 机延误(每步): {res['mean_motor_delay']:.2f}  |  非机: {res['mean_non_motor_delay']:.2f}"
                    )
                    if "baseline_mean_reward" in res:
                        txt += (
                            f"\n[基线] 平均奖励: {res['baseline_mean_reward']:.2f}  |  "
                            f"机排队(每步): {res['baseline_mean_motor_queue']:.2f}  |  非机: {res['baseline_mean_non_motor_queue']:.2f}\n"
                            f"[基线] 机延误(每步): {res['baseline_mean_motor_delay']:.2f}  |  非机: {res['baseline_mean_non_motor_delay']:.2f}"
                        )
                    self.eval_result_label.configure(text=txt)
                    # 相位使用统计（若有），用于小柱状图
                    self._eval_phase_counts = res.get("phase_counts", []) or []
                    self._eval_phase_counts_baseline = res.get("baseline_phase_counts", []) or []
                    self._eval_phase_names = res.get("phase_names", []) or []
                    self._update_phase_chart()
                elif isinstance(msg, tuple) and len(msg) == 8 and msg[0] == "__episode__":
                    # 单个 episode 的指标，用于画评估曲线
                    _, ep_idx, total_ep, reward, m_q, nm_q, m_d, nm_d = msg
                    d = self._eval_plot_data
                    d["ep"].append(int(ep_idx))
                    d["reward"].append(float(reward))
                    d["motor_delay"].append(float(m_d))
                    d["non_motor_delay"].append(float(nm_d))
                    self._update_eval_chart()
                else:
                    self.eval_log.insert("end", msg + "\n")
                    self.eval_log.see("end")
        except queue.Empty:
            pass
        if self._eval_thread is not None and not self._eval_thread.is_alive():
            self._eval_thread = None
            self.eval_start_btn.configure(state="normal")
            self.eval_stop_btn.configure(state="disabled")
        self.root.after(200, self._poll_eval_queue)

    def _on_yolo_browse(self):
        path = filedialog.askopenfilename(
            initialdir=os.path.join(PROJECT_ROOT, "checkpoints"),
            title="选择 YOLO 模型权重文件",
            filetypes=[("YOLO 模型", "*.pt *.onnx"), ("所有文件", "*.*")]
        )
        if path:
            rel = os.path.relpath(path, PROJECT_ROOT) if path.startswith(PROJECT_ROOT) else path
            # 使用下拉框保存/显示 YOLO 模型路径
            values = list(self.yolo_model_combo.cget("values"))
            if rel not in values:
                values.append(rel)
                self.yolo_model_combo.configure(values=values)
            self.yolo_model_combo.set(rel)

    def _on_detect_browse(self):
        path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[("视频", "*.mp4 *.avi *.mkv *.mov"), ("所有文件", "*.*")]
        )
        if path:
            self.detect_video_entry.delete(0, "end")
            self.detect_video_entry.insert(0, path)

    def _on_detect_start(self):
        use_camera = self._detect_source == "camera"
        source = 0 if use_camera else self.detect_video_entry.get().strip()
        if not use_camera and not source:
            messagebox.showwarning("提示", "请选择视频文件或使用摄像头。")
            return
        if not use_camera and not os.path.isfile(source):
            messagebox.showerror("错误", "视频文件不存在。")
            return
        cp = self.detect_model_combo.get().strip()
        if not cp:
            messagebox.showwarning("提示", "请选择已训练的模型文件。")
            return
        full = os.path.join(PROJECT_ROOT, cp) if not os.path.isabs(cp) else cp
        if not os.path.isfile(full):
            messagebox.showerror("错误", f"模型文件不存在: {cp}")
            return
        try:
            from env.config_loader import load_train_config, load_intersection_config
            from env.sim_env import SimTrafficEnv
            from agent.dqn import DQNAgent
            train_cfg = load_train_config()
            _mode_map = {"自动": "auto", "省电": "low", "平衡": "medium", "高性能": "high"}
            gui_mode = _mode_map.get(self.detect_resource_combo.get().strip(), "auto")
            try:
                from utils.resource_profile import get_device_for_detection, get_detection_limits
                detect_device = get_device_for_detection(gui_mode)
                detect_limits = get_detection_limits(gui_mode)
            except ImportError:
                detect_device = "cpu"
                detect_limits = {"target_fps": 3.0, "max_width": 640, "max_height": 480, "inference_every_n": 1}
            env = SimTrafficEnv(train_config=train_cfg, intersection_name=train_cfg.get("intersection", "intersection/cross_4arm.yaml"))
            agent = DQNAgent(
                state_dim=env.state_dim,
                n_actions=env.n_actions,
                hidden_dims=train_cfg.get("network", {}).get("hidden_dims", [128, 128]),
                buffer_size=100,
                batch_size=16,
                device=detect_device,
            )
            agent.load(full)
            inter_cfg = load_intersection_config(train_cfg.get("intersection", "intersection/cross_4arm.yaml"))
            phase_names = [p.get("name", f"相位{p.get('id', i)}") for i, p in enumerate(inter_cfg.get("phases", []))]
        except Exception as e:
            messagebox.showerror("错误", f"加载模型或配置失败: {e}")
            return
        self._detect_stop.clear()
        self._detect_result_queue = queue.Queue(maxsize=2)
        self.detect_start_btn.configure(state="disabled")
        self.detect_stop_btn.configure(state="normal")
        self.detect_phase_label.configure(text="初始化中...")
        self.detect_counts_label.configure(text="北: 0  南: 0  东: 0  西: 0")
        self.detect_total_label.configure(text="0")
        self.detect_classes_label.configure(text="等待检测...", text_color=("gray50", "gray70"))
        self.detect_status_label.configure(text="正在检测...", text_color=("#2e7d32", "#81c784"))
        # 重置相位使用分布，检测过程中会实时更新
        self._detect_phase_counts = []
        self._detect_phase_names = phase_names.copy()  # 保存相位名称
        self._update_detect_phase_chart()

        def run():
            try:
                import cv2
            except ImportError:
                try:
                    self._detect_result_queue.put_nowait(("error", "无法加载 OpenCV。请先执行: pip install \"numpy<2\" 后重试。"))
                except Exception:
                    pass
                return
            try:
                from gui.detection_runner import run_detection_loop, DETECTION_METHOD_BGSUB, DETECTION_METHOD_YOLO
                method_str = self.detect_method_combo.get().strip()
                detection_method = DETECTION_METHOD_YOLO if method_str == "YOLO检测" else DETECTION_METHOD_BGSUB
                yolo_path = None
                if detection_method == DETECTION_METHOD_YOLO:
                    yolo_sel = self.yolo_model_combo.get().strip() if hasattr(self, "yolo_model_combo") else ""
                    if yolo_sel:
                        # 既支持相对路径(相对于项目根)也支持绝对路径
                        cand = yolo_sel
                        if not os.path.isabs(cand):
                            cand_abs = os.path.join(PROJECT_ROOT, cand)
                        else:
                            cand_abs = cand
                        if os.path.isfile(cand_abs):
                            yolo_path = cand_abs
                run_detection_loop(
                    source=source,
                    agent=agent,
                    state_dim=env.state_dim,
                    n_phases=env.n_actions,
                    phase_names=phase_names,
                    stop_event=self._detect_stop,
                    result_queue=self._detect_result_queue,
                    use_camera=use_camera,
                    min_phase_seconds=5.0,
                    target_fps=detect_limits.get("target_fps", 3.0),
                    max_width=detect_limits.get("max_width", 640),
                    max_height=detect_limits.get("max_height", 480),
                    inference_every_n=detect_limits.get("inference_every_n", 1),
                    detection_method=detection_method,
                    yolo_model_path=yolo_path,  # None 时由检测模块自动使用默认 yolov8n.pt
                )
            except Exception as ex:
                try:
                    self._detect_result_queue.put_nowait(("error", str(ex)))
                except Exception:
                    pass

        self._detect_thread = threading.Thread(target=run, daemon=True)
        self._detect_thread.start()

    def _on_detect_stop(self):
        self._detect_stop.set()
        self.detect_stop_btn.configure(state="disabled")

    def _poll_detect_queue(self):
        try:
            while True:
                msg = self._detect_result_queue.get_nowait()
                if msg[0] == "error":
                    messagebox.showerror("检测错误", msg[1])
                    self.detect_start_btn.configure(state="normal")
                    self.detect_stop_btn.configure(state="disabled")
                    self.detect_status_label.configure(text="检测失败", text_color=("#c62828", "#ef5350"))
                elif msg[0] == "done":
                    self.detect_start_btn.configure(state="normal")
                    self.detect_stop_btn.configure(state="disabled")
                    self.detect_status_label.configure(text="已停止", text_color=("gray50", "gray70"))
                elif msg[0] == "status":
                    # 后端类型 + FPS 状态更新
                    _, backend, fps = msg
                    try:
                        if fps and fps > 0:
                            self.detect_status_label.configure(
                                text=f"{backend}  |  {fps:.1f} FPS",
                                text_color=("#2e7d32", "#81c784"),
                            )
                        else:
                            self.detect_status_label.configure(
                                text=f"{backend} 初始化中…",
                                text_color=("gray50", "gray70"),
                            )
                    except Exception:
                        pass
                elif msg[0] == "phase_stats":
                    # 实时检测阶段的相位使用统计，收到即刷新图表
                    try:
                        if len(msg) >= 3:
                            _, counts, phase_names = msg
                            self._detect_phase_counts = list(counts)
                            self._detect_phase_names = list(phase_names) if phase_names else []
                        else:
                            _, counts = msg
                            self._detect_phase_counts = list(counts)
                        self._update_detect_phase_chart()
                    except Exception:
                        pass
                elif msg[0] == "frame":
                    # 兼容新旧格式：新格式包含detections，旧格式没有
                    if len(msg) >= 6:
                        _, frame_bgr, phase_idx, phase_name, counts, detections = msg
                    else:
                        _, frame_bgr, phase_idx, phase_name, counts = msg
                        detections = []
                    from PIL import Image, ImageTk
                    import tkinter as tk
                    try:
                        import cv2
                    except ImportError:
                        continue
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(frame_rgb)
                    
                    # 保存原始图片，用于窗口大小变化时重新缩放
                    self._last_frame_img = img.copy()
                    
                    # 获取画布实际尺寸（填满整个显示区域）
                    self._canvas_inner.update_idletasks()
                    cw = self._canvas_inner.winfo_width()
                    ch = self._canvas_inner.winfo_height()
                    
                    # 如果画布还没初始化，使用默认大小
                    if cw <= 1 or ch <= 1:
                        cw = 800
                        ch = 600
                    
                    # 计算缩放比例，让图片尽可能大地填满画布（保持宽高比）
                    img_w, img_h = img.size
                    if img_w > 0 and img_h > 0:
                        scale_w = cw / img_w
                        scale_h = ch / img_h
                        # 选择较大的比例，让图片填满画布（可能会裁剪边缘，但显示更大更清晰）
                        scale = max(scale_w, scale_h)
                        
                        new_w = int(img_w * scale)
                        new_h = int(img_h * scale)
                        
                        # 高质量缩放（兼容不同PIL版本）
                        try:
                            # 新版本PIL
                            img_resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                        except AttributeError:
                            # 旧版本PIL使用Image.LANCZOS
                            img_resized = img.resize((new_w, new_h), Image.LANCZOS)
                        self._photo = ImageTk.PhotoImage(img_resized)
                        
                        self._canvas_inner.delete("all")
                        # 居中显示，填满画布
                        self._canvas_inner.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")
                    else:
                        # 如果图片尺寸无效，使用原图
                        try:
                            img_resized = img.resize((cw, ch), Image.Resampling.LANCZOS)
                        except AttributeError:
                            img_resized = img.resize((cw, ch), Image.LANCZOS)
                        self._photo = ImageTk.PhotoImage(img_resized)
                        self._canvas_inner.delete("all")
                        self._canvas_inner.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")
                    
                    # 更新相位显示（确保中文正确显示）
                    phase_display = str(phase_name) if phase_name else f"相位{phase_idx}"
                    self.detect_phase_label.configure(text=phase_display)
                    
                    # 更新各方向检测数（更清晰的格式）
                    n_count = int(counts.get('N', 0))
                    s_count = int(counts.get('S', 0))
                    e_count = int(counts.get('E', 0))
                    w_count = int(counts.get('W', 0))
                    counts_text = f"北: {n_count}  南: {s_count}  东: {e_count}  西: {w_count}"
                    self.detect_counts_label.configure(text=counts_text)
                    
                    # 更新总检测数
                    total = n_count + s_count + e_count + w_count
                    self.detect_total_label.configure(text=str(total))
                    
                    # 如果有检测结果，显示分类统计
                    if detections and len(detections) > 0:
                        # 统计各类别
                        class_counts = {}
                        for det in detections:
                            cls = det.get("class", "unknown")
                            class_counts[cls] = class_counts.get(cls, 0) + 1
                        
                        # 构建分类统计文本
                        class_text_parts = []
                        class_map = {
                            "car": "汽车",
                            "truck": "卡车", 
                            "bus": "公交",
                            "motorcycle": "摩托",
                            "bicycle": "自行车",
                            "person": "行人"
                        }
                        for cls, cnt in sorted(class_counts.items()):
                            cls_cn = class_map.get(cls, cls)
                            class_text_parts.append(f"{cls_cn}:{cnt}")
                        
                        if class_text_parts:
                            detail_text = " | ".join(class_text_parts)
                            self.detect_classes_label.configure(text=detail_text, text_color=("#2e7d32", "#81c784"))
                    else:
                        self.detect_classes_label.configure(text="未检测到目标", text_color=("gray50", "gray70"))
        except queue.Empty:
            pass
        if self._detect_thread is not None and not self._detect_thread.is_alive():
            self._detect_thread = None
            self.detect_start_btn.configure(state="normal")
            self.detect_stop_btn.configure(state="disabled")
        self.root.after(100, self._poll_detect_queue)

    def run(self):
        self.root.mainloop()


def main():
    import sys
    if getattr(sys, "frozen", False):
        os.chdir(os.path.dirname(sys.executable))
    else:
        os.chdir(PROJECT_ROOT)
    app = AppCtk()
    app.run()


if __name__ == "__main__":
    main()
