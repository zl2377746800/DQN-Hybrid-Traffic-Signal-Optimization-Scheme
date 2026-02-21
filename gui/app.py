# -*- coding: utf-8 -*-
"""
桌面主界面：训练、评估、实时检测（视频/摄像头）、关于。Tkinter + 统一主题。
"""
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

from gui.styles import apply_theme, card, PAD, FONT_TITLE, FONT_HEAD, FONT_BODY, FONT_MONO, ACCENT, SUCCESS, BG_CARD, FG

GUI_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(GUI_DIR)


def _config_path(name: str) -> str:
    if name.startswith("intersection/"):
        return os.path.join("config", name)
    return os.path.join("config", name)


def _list_checkpoints() -> list:
    cp_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    if not os.path.isdir(cp_dir):
        return []
    return [os.path.join("checkpoints", n) for n in sorted(os.listdir(cp_dir)) if n.endswith(".pt")]


class App:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("DQN 机非混行信号灯优化系统")
        self.root.minsize(780, 580)
        self.root.geometry("960x640")
        self.root.configure(bg="#1e293b")
        apply_theme(self.root)

        self._train_stop = threading.Event()
        self._train_thread = None
        self._eval_stop = threading.Event()
        self._eval_thread = None
        self._detect_stop = threading.Event()
        self._detect_thread = None
        self._detect_result_queue = queue.Queue(maxsize=2)
        self._photo = None
        self._resource_mode_var = tk.StringVar(value="自动")

        self._build_ui()
        self._poll_train_queue()
        self._poll_eval_queue()
        self._poll_detect_queue()

    def _build_ui(self):
        nb = ttk.Notebook(self.root)
        nb.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
        nb.add(self._build_train_frame(nb), text="  训练  ")
        nb.add(self._build_eval_frame(nb), text="  评估  ")
        nb.add(self._build_detect_frame(nb), text="  实时检测与调灯  ")
        nb.add(self._build_about_frame(nb), text="  关于  ")

    def _build_train_frame(self, parent):
        f = card(parent)
        # 必须用 tk.Label，不要用 ttk.Label 或 style="TLabel.Title"，否则部分系统报 Layout not found
        tk.Label(f, text="模型训练", bg=BG_CARD, fg=ACCENT, font=FONT_TITLE).pack(anchor=tk.W)
        ttk.Label(f, text="选择训练配置并启动训练，支持中途停止。性能模式可减轻 CPU/GPU 占用。", style="TLabel").pack(anchor=tk.W)
        row0 = ttk.Frame(f)
        row0.pack(fill=tk.X, pady=(PAD, PAD))
        ttk.Label(row0, text="性能模式:", style="TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.resource_mode_combo = ttk.Combobox(row0, textvariable=self._resource_mode_var, values=["自动", "省电", "平衡", "高性能"], width=8, state="readonly")
        self.resource_mode_combo.pack(side=tk.LEFT, padx=2)
        if not self._resource_mode_var.get():
            self._resource_mode_var.set("自动")
        ttk.Label(row0, text="训练配置:", style="TLabel").pack(side=tk.LEFT, padx=(12, 8))
        self.train_config_var = tk.StringVar()
        try:
            from env.config_loader import list_train_configs
            configs = list_train_configs() or ["train.yaml"]
        except Exception:
            configs = ["train.yaml"]
        self.train_config_combo = ttk.Combobox(row0, textvariable=self.train_config_var, values=configs, width=26, state="readonly")
        self.train_config_combo.pack(side=tk.LEFT, padx=4)
        if configs:
            self.train_config_combo.set(configs[0])
        self.train_start_btn = ttk.Button(row0, text="开始训练", style="Accent.TButton", command=self._on_train_start)
        self.train_start_btn.pack(side=tk.LEFT, padx=12)
        self.train_stop_btn = ttk.Button(row0, text="停止", style="Danger.TButton", command=self._on_train_stop, state=tk.DISABLED)
        self.train_stop_btn.pack(side=tk.LEFT, padx=4)
        tk.Label(f, text="进度", bg=BG_CARD, fg=FG, font=FONT_HEAD).pack(anchor=tk.W, pady=(8, 4))
        self.train_progress = ttk.Progressbar(f, mode="determinate")
        self.train_progress.pack(fill=tk.X, pady=(0, 4))
        self.train_progress_label = ttk.Label(f, text="0 / 0", style="TLabel")
        self.train_progress_label.pack(anchor=tk.W)
        tk.Label(f, text="训练曲线", bg=BG_CARD, fg=FG, font=FONT_HEAD).pack(anchor=tk.W, pady=(12, 4))
        self._train_plot_data = {"step": [], "reward": [], "loss": [], "epsilon": []}
        self._train_chart_frame = ttk.Frame(f)
        self._train_chart_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 4))
        self._train_status_label = ttk.Label(f, text="", style="TLabel", foreground="gray")
        self._train_status_label.pack(anchor=tk.W)
        self._train_log_queue = queue.Queue()
        self._train_fig = self._train_axs = self._train_canvas = None
        self._init_train_chart()
        return f

    def _init_train_chart(self):
        try:
            import matplotlib
            matplotlib.use("TkAgg")
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
            self._train_fig = Figure(figsize=(5.2, 2.4), dpi=100, facecolor="#1e293b", edgecolor="none")
            self._train_axs = self._train_fig.subplots(1, 3)
            for ax in self._train_axs:
                ax.set_facecolor("#1e293b")
                ax.tick_params(colors="gray70", labelsize=8)
                ax.spines["bottom"].set_color("gray50")
                ax.spines["left"].set_color("gray50")
            self._train_axs[0].set_title("奖励 (平均)", color="gray80", fontsize=10)
            self._train_axs[1].set_title("Loss", color="gray80", fontsize=10)
            self._train_axs[2].set_title("Epsilon", color="gray80", fontsize=10)
            self._train_fig.tight_layout()
            self._train_canvas = FigureCanvasTkAgg(self._train_fig, master=self._train_chart_frame)
            self._train_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        except Exception:
            self._train_fig = self._train_axs = self._train_canvas = None

    def _update_train_chart(self):
        if not self._train_axs or not self._train_plot_data["step"]:
            return
        try:
            d = self._train_plot_data
            for ax in self._train_axs:
                ax.clear()
                ax.set_facecolor("#1e293b")
                ax.tick_params(colors="gray70", labelsize=8)
                ax.spines["bottom"].set_color("gray50")
                ax.spines["left"].set_color("gray50")
            self._train_axs[0].set_title("奖励 (平均)", color="gray80", fontsize=10)
            self._train_axs[0].set_xlabel("批次 (step)", color="gray70", fontsize=9)
            self._train_axs[0].set_ylabel("奖励", color="gray70", fontsize=9)
            self._train_axs[0].plot(d["step"], d["reward"], color="#38bdf8", linewidth=1.2)
            self._train_axs[1].set_title("Loss", color="gray80", fontsize=10)
            self._train_axs[1].set_xlabel("批次 (step)", color="gray70", fontsize=9)
            self._train_axs[1].set_ylabel("Loss", color="gray70", fontsize=9)
            self._train_axs[1].plot(d["step"], d["loss"], color="#4ade80", linewidth=1.2)
            self._train_axs[2].set_title("Epsilon", color="gray80", fontsize=10)
            self._train_axs[2].set_xlabel("批次 (step)", color="gray70", fontsize=9)
            self._train_axs[2].set_ylabel("Epsilon", color="gray70", fontsize=9)
            self._train_axs[2].plot(d["step"], d["epsilon"], color="#fb923c", linewidth=1.2)
            self._train_fig.tight_layout()
            self._train_canvas.draw_idle()
        except Exception:
            pass

    def _build_eval_frame(self, parent):
        f = card(parent)
        tk.Label(f, text="模型评估", bg=BG_CARD, fg=ACCENT, font=FONT_TITLE).pack(anchor=tk.W)
        ttk.Label(f, text="加载已训练模型，在仿真中跑若干回合并查看指标。", style="TLabel").pack(anchor=tk.W)
        row0 = ttk.Frame(f)
        row0.pack(fill=tk.X, pady=(PAD, PAD))
        ttk.Label(row0, text="模型文件:", style="TLabel").pack(side=tk.LEFT, padx=(0, 8))
        self.eval_checkpoint_var = tk.StringVar()
        cps = _list_checkpoints()
        self.eval_checkpoint_combo = ttk.Combobox(row0, textvariable=self.eval_checkpoint_var, values=cps, width=34)
        self.eval_checkpoint_combo.pack(side=tk.LEFT, padx=4)
        if cps:
            self.eval_checkpoint_combo.set(cps[0])
        ttk.Button(row0, text="浏览…", command=self._on_eval_browse).pack(side=tk.LEFT, padx=6)
        row1 = ttk.Frame(f)
        row1.pack(fill=tk.X, pady=6)
        ttk.Label(row1, text="训练配置:", style="TLabel").pack(side=tk.LEFT, padx=(0, 8))
        self.eval_config_var = tk.StringVar()
        try:
            from env.config_loader import list_train_configs
            configs = list_train_configs() or ["train.yaml"]
        except Exception:
            configs = ["train.yaml"]
        self.eval_config_combo = ttk.Combobox(row1, textvariable=self.eval_config_var, values=configs, width=26, state="readonly")
        self.eval_config_combo.pack(side=tk.LEFT, padx=4)
        if configs:
            self.eval_config_combo.set(configs[0])
        ttk.Label(row1, text="Episode 数:", style="TLabel").pack(side=tk.LEFT, padx=(12, 4))
        self.eval_n_var = tk.StringVar(value="10")
        ttk.Spinbox(row1, from_=1, to=100, textvariable=self.eval_n_var, width=6).pack(side=tk.LEFT, padx=4)
        self.eval_start_btn = ttk.Button(row1, text="开始评估", style="Accent.TButton", command=self._on_eval_start)
        self.eval_start_btn.pack(side=tk.LEFT, padx=12)
        self.eval_stop_btn = ttk.Button(row1, text="停止", style="Danger.TButton", command=self._on_eval_stop, state=tk.DISABLED)
        self.eval_stop_btn.pack(side=tk.LEFT, padx=4)
        tk.Label(f, text="日志与结果", bg=BG_CARD, fg=FG, font=FONT_HEAD).pack(anchor=tk.W, pady=(8, 4))
        self.eval_log = scrolledtext.ScrolledText(f, height=8, state=tk.DISABLED, wrap=tk.WORD, font=FONT_MONO, bg="#334155", fg="#e2e8f0", insertbackground="#e2e8f0")
        self.eval_log.pack(fill=tk.X, pady=(0, 6))
        self.eval_result_label = ttk.Label(f, text="", style="TLabel", foreground=SUCCESS)
        self.eval_result_label.pack(anchor=tk.W)
        self._eval_log_queue = queue.Queue()
        return f

    def _build_detect_frame(self, parent):
        f = card(parent)
        tk.Label(f, text="实时检测与动态调灯", bg=BG_CARD, fg=ACCENT, font=FONT_TITLE).pack(anchor=tk.W)
        ttk.Label(f, text="选择视频文件或开启摄像头，系统将检测各方向车流并由 DQN 给出建议相位。性能模式可降低占用。", style="TLabel").pack(anchor=tk.W)
        top = ttk.Frame(f)
        top.pack(fill=tk.X, pady=(PAD, PAD))
        ttk.Label(top, text="性能模式:", style="TLabel").pack(side=tk.LEFT, padx=(0, 4))
        self.detect_resource_combo = ttk.Combobox(top, textvariable=self._resource_mode_var, values=["自动", "省电", "平衡", "高性能"], width=8, state="readonly")
        self.detect_resource_combo.pack(side=tk.LEFT, padx=2)
        ttk.Label(top, text="输入源:", style="TLabel").pack(side=tk.LEFT, padx=(10, 8))
        self.detect_source_var = tk.StringVar(value="camera")
        ttk.Radiobutton(top, text="摄像头", variable=self.detect_source_var, value="camera", style="TCheckbutton").pack(side=tk.LEFT, padx=4)
        ttk.Radiobutton(top, text="视频文件", variable=self.detect_source_var, value="video", style="TCheckbutton").pack(side=tk.LEFT, padx=4)
        self.detect_video_path = tk.StringVar()
        self.detect_video_entry = ttk.Entry(top, textvariable=self.detect_video_path, width=32)
        self.detect_video_entry.pack(side=tk.LEFT, padx=6)
        ttk.Button(top, text="选择视频…", command=self._on_detect_browse).pack(side=tk.LEFT, padx=4)
        ttk.Label(top, text="模型:", style="TLabel").pack(side=tk.LEFT, padx=(12, 4))
        self.detect_model_var = tk.StringVar()
        cps = _list_checkpoints()
        self.detect_model_combo = ttk.Combobox(top, textvariable=self.detect_model_var, values=cps, width=28)
        self.detect_model_combo.pack(side=tk.LEFT, padx=4)
        if cps:
            self.detect_model_combo.set(cps[0])
        self.detect_start_btn = ttk.Button(top, text="开始检测", style="Accent.TButton", command=self._on_detect_start)
        self.detect_start_btn.pack(side=tk.LEFT, padx=10)
        self.detect_stop_btn = ttk.Button(top, text="停止", style="Danger.TButton", command=self._on_detect_stop, state=tk.DISABLED)
        self.detect_stop_btn.pack(side=tk.LEFT, padx=4)
        content = ttk.Frame(f)
        content.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        left = ttk.Frame(content)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        tk.Label(left, text="画面（区域检测 + 建议相位）", bg=BG_CARD, fg=FG, font=FONT_HEAD).pack(anchor=tk.W)
        self.detect_canvas = tk.Canvas(left, bg="#1e293b", highlightthickness=0)
        self.detect_canvas.pack(fill=tk.BOTH, expand=True)
        right = ttk.Frame(content, style="Card.TFrame", padding=8)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        tk.Label(right, text="当前建议", bg=BG_CARD, fg=FG, font=FONT_HEAD).pack(anchor=tk.W)
        self.detect_phase_label = tk.Label(right, text="—", bg=BG_CARD, fg=ACCENT, font=FONT_TITLE)
        self.detect_phase_label.pack(anchor=tk.W, pady=4)
        tk.Label(right, text="各方向检测数", bg=BG_CARD, fg=FG, font=FONT_HEAD).pack(anchor=tk.W, pady=(12, 4))
        self.detect_counts_label = tk.Label(right, text="北: —  南: —  东: —  西: —", bg=BG_CARD, fg=FG, font=FONT_BODY)
        self.detect_counts_label.pack(anchor=tk.W)
        tk.Label(right, text="说明：画面中绿框为检测区域，上方显示 DQN 建议的当前相位；可将该建议用于实际信号机调灯。", bg=BG_CARD, fg=FG, font=FONT_BODY, wraplength=220).pack(anchor=tk.W, pady=(12, 0))
        return f

    def _build_about_frame(self, parent):
        f = card(parent)
        tk.Label(f, text="关于本系统", bg=BG_CARD, fg=ACCENT, font=FONT_TITLE).pack(anchor=tk.W)
        about_text = """
基于深度学习(DQN)的城区次干道路口「机非混行」动态信号灯优化系统。

• 训练：选择训练配置后点击「开始训练」，在页面内查看日志与进度，支持中途停止。
• 评估：选择模型与配置、Episode 数后运行评估，查看平均延误与排队等指标。
• 实时检测与调灯：选择视频或摄像头 + 已训练模型，系统对画面分区域检测车流密度，经 DQN 计算后给出建议相位，可用于动态调整红绿灯。
• 配置文件位于 config/；路口配置在 config/intersection/。真实信号机对接见 interface/README.md。
        """
        ttk.Label(f, text=about_text.strip(), style="TLabel", justify=tk.LEFT).pack(anchor=tk.W)
        return f

    def _on_train_start(self):
        cfg = self.train_config_var.get().strip()
        if not cfg:
            messagebox.showwarning("提示", "请选择训练配置。")
            return
        config_path = _config_path(cfg)
        if not os.path.isfile(os.path.join(PROJECT_ROOT, config_path)):
            messagebox.showerror("错误", f"配置文件不存在: {config_path}")
            return
        self._train_stop.clear()
        self._train_log_queue = queue.Queue()
        self.train_start_btn.config(state=tk.DISABLED)
        self.train_stop_btn.config(state=tk.NORMAL)
        self.train_progress["value"] = 0
        self.train_progress["maximum"] = 100
        self.train_progress_label.config(text="0 / 0")
        self._train_plot_data = {"step": [], "reward": [], "loss": [], "epsilon": []}
        self._train_status_label.config(text="")
        self._update_train_chart()

        def progress_cb(current: int, total: int):
            self._train_log_queue.put(("progress", current, total))

        _mode_map = {"自动": "auto", "省电": "low", "平衡": "medium", "高性能": "high"}
        mode_override = _mode_map.get(self._resource_mode_var.get().strip(), "auto")

        def run():
            from gui.train_runner import run_training
            run_training(config_path, self._train_log_queue, self._train_stop, progress_cb, mode_override=mode_override)

        self._train_thread = threading.Thread(target=run, daemon=True)
        self._train_thread.start()

    def _on_train_stop(self):
        self._train_stop.set()
        self.train_stop_btn.config(state=tk.DISABLED)

    def _poll_train_queue(self):
        try:
            while True:
                msg = self._train_log_queue.get_nowait()
                if isinstance(msg, tuple) and len(msg) == 3 and msg[0] == "progress":
                    _, current, total = msg
                    if total and total > 0:
                        self.train_progress["maximum"] = total
                        self.train_progress["value"] = current
                        self.train_progress_label.config(text=f"{current} / {total}")
                elif isinstance(msg, tuple) and len(msg) == 5 and msg[0] == "plot":
                    _, step, reward, loss, eps = msg
                    self._train_plot_data["step"].append(step)
                    self._train_plot_data["reward"].append(reward)
                    self._train_plot_data["loss"].append(loss)
                    self._train_plot_data["epsilon"].append(eps)
                    self._update_train_chart()
                elif isinstance(msg, str):
                    self._train_status_label.config(text=msg)
        except queue.Empty:
            pass
        if self._train_thread is not None and not self._train_thread.is_alive():
            self._train_thread = None
            self.train_start_btn.config(state=tk.NORMAL)
            self.train_stop_btn.config(state=tk.DISABLED)
        self.root.after(200, self._poll_train_queue)

    def _on_eval_browse(self):
        path = filedialog.askopenfilename(
            initialdir=os.path.join(PROJECT_ROOT, "checkpoints"),
            title="选择模型文件",
            filetypes=[("PyTorch 模型", "*.pt"), ("所有文件", "*.*")]
        )
        if path:
            rel = os.path.relpath(path, PROJECT_ROOT) if path.startswith(PROJECT_ROOT) else path
            self.eval_checkpoint_var.set(rel)

    def _on_eval_start(self):
        cp = self.eval_checkpoint_var.get().strip()
        if not cp:
            messagebox.showwarning("提示", "请选择或输入模型文件路径。")
            return
        full = os.path.join(PROJECT_ROOT, cp) if not os.path.isabs(cp) else cp
        if not os.path.isfile(full):
            messagebox.showerror("错误", f"文件不存在: {cp}")
            return
        try:
            n = int(self.eval_n_var.get())
        except ValueError:
            n = 10
        cfg = self.eval_config_var.get().strip() or "train.yaml"
        config_path = _config_path(cfg)
        self._eval_stop.clear()
        self._eval_log_queue = queue.Queue()
        self.eval_start_btn.config(state=tk.DISABLED)
        self.eval_stop_btn.config(state=tk.NORMAL)
        self.eval_result_label.config(text="")
        self.eval_log.config(state=tk.NORMAL)
        self.eval_log.delete(1.0, tk.END)
        self.eval_log.config(state=tk.DISABLED)
        def run():
            from gui.eval_runner import run_evaluation
            run_evaluation(full, config_path, n, 123, self._eval_log_queue, self._eval_stop)

        self._eval_thread = threading.Thread(target=run, daemon=True)
        self._eval_thread.start()

    def _on_eval_stop(self):
        self._eval_stop.set()
        self.eval_stop_btn.config(state=tk.DISABLED)

    def _poll_eval_queue(self):
        try:
            while True:
                msg = self._eval_log_queue.get_nowait()
                if isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "__result__":
                    _, res = msg
                    s = (
                        f"Episodes: {res['episodes']}  |  总步数: {res['total_steps']}\n"
                        f"平均奖励: {res['mean_reward']:.2f}\n"
                        f"机动车平均排队(每步): {res['mean_motor_queue']:.2f}  |  非机动车: {res['mean_non_motor_queue']:.2f}\n"
                        f"机动车平均延误(每步): {res['mean_motor_delay']:.2f}  |  非机动车: {res['mean_non_motor_delay']:.2f}"
                    )
                    self.eval_result_label.config(text=s)
                else:
                    self.eval_log.config(state=tk.NORMAL)
                    self.eval_log.insert(tk.END, msg + "\n")
                    self.eval_log.see(tk.END)
                    self.eval_log.config(state=tk.DISABLED)
        except queue.Empty:
            pass
        if self._eval_thread is not None and not self._eval_thread.is_alive():
            self._eval_thread = None
            self.eval_start_btn.config(state=tk.NORMAL)
            self.eval_stop_btn.config(state=tk.DISABLED)
        self.root.after(200, self._poll_eval_queue)

    def _on_detect_browse(self):
        path = filedialog.askopenfilename(
            title="选择视频文件",
            filetypes=[("视频", "*.mp4 *.avi *.mkv *.mov"), ("所有文件", "*.*")]
        )
        if path:
            self.detect_video_path.set(path)

    def _on_detect_start(self):
        use_camera = self.detect_source_var.get() == "camera"
        source = 0 if use_camera else self.detect_video_path.get().strip()
        if not use_camera and not source:
            messagebox.showwarning("提示", "请选择视频文件或使用摄像头。")
            return
        if not use_camera and not os.path.isfile(source):
            messagebox.showerror("错误", "视频文件不存在。")
            return
        cp = self.detect_model_var.get().strip()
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
            gui_mode = _mode_map.get(self._resource_mode_var.get().strip(), "auto")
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
        self.detect_start_btn.config(state=tk.DISABLED)
        self.detect_stop_btn.config(state=tk.NORMAL)
        self.detect_phase_label.config(text="—")
        self.detect_counts_label.config(text="北: —  南: —  东: —  西: —")

        def run():
            try:
                import cv2
            except ImportError:
                try:
                    self._detect_result_queue.put_nowait((
                        "error",
                        "无法加载 OpenCV（通常因 NumPy 2.x 与 OpenCV 不兼容）。\n请先执行: pip install \"numpy<2\" 后重试。"
                    ))
                except Exception:
                    pass
                return
            try:
                from gui.detection_runner import run_detection_loop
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
        self.detect_stop_btn.config(state=tk.DISABLED)

    def _poll_detect_queue(self):
        try:
            while True:
                msg = self._detect_result_queue.get_nowait()
                if msg[0] == "error":
                    messagebox.showerror("检测错误", msg[1])
                    self.detect_start_btn.config(state=tk.NORMAL)
                    self.detect_stop_btn.config(state=tk.DISABLED)
                elif msg[0] == "done":
                    self.detect_start_btn.config(state=tk.NORMAL)
                    self.detect_stop_btn.config(state=tk.DISABLED)
                elif msg[0] == "frame":
                    _, frame_bgr, phase_idx, phase_name, counts = msg
                    from PIL import Image, ImageTk
                    try:
                        import cv2
                    except ImportError:
                        continue
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(frame_rgb)
                    cw = max(self.detect_canvas.winfo_width(), 320)
                    ch = max(self.detect_canvas.winfo_height(), 240)
                    # 兼容不同PIL版本
                    try:
                        img.thumbnail((cw, ch), Image.Resampling.LANCZOS)
                    except AttributeError:
                        img.thumbnail((cw, ch), Image.LANCZOS)
                    self._photo = ImageTk.PhotoImage(img)
                    self.detect_canvas.delete("all")
                    self.detect_canvas.create_image(cw // 2, ch // 2, image=self._photo)
                    self.detect_phase_label.config(text=phase_name)
                    self.detect_counts_label.config(text=f"北: {int(counts.get('N',0))}  南: {int(counts.get('S',0))}  东: {int(counts.get('E',0))}  西: {int(counts.get('W',0))}")
        except queue.Empty:
            pass
        if self._detect_thread is not None and not self._detect_thread.is_alive():
            self._detect_thread = None
            self.detect_start_btn.config(state=tk.NORMAL)
            self.detect_stop_btn.config(state=tk.DISABLED)
        self.root.after(100, self._poll_detect_queue)

    def run(self):
        self.root.mainloop()


def main():
    import sys
    if getattr(sys, "frozen", False):
        os.chdir(os.path.dirname(sys.executable))
    else:
        os.chdir(PROJECT_ROOT)
    app = App()
    app.run()


if __name__ == "__main__":
    main()
