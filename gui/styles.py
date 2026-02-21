# -*- coding: utf-8 -*-
"""
界面样式：统一配色、字体、圆角与间距，使桌面程序更美观。
"""
import tkinter as tk
from tkinter import ttk


# 主色：深蓝灰背景 + 青绿强调
BG_DARK = "#1e293b"
BG_CARD = "#334155"
BG_INPUT = "#475569"
FG = "#f1f5f9"
ACCENT = "#22d3ee"
ACCENT_HOVER = "#67e8f9"
SUCCESS = "#4ade80"
WARNING = "#fbbf24"
DANGER = "#f87171"
BORDER = "#64748b"

FONT_FAMILY = "Microsoft YaHei UI"  # Windows 中文常见；其他系统会回退到默认
FONT_TITLE = (FONT_FAMILY, 14, "bold")
FONT_HEAD = (FONT_FAMILY, 11, "bold")
FONT_BODY = (FONT_FAMILY, 10)
FONT_MONO = ("Consolas", 9)
FONT_SMALL = (FONT_FAMILY, 9)

PAD = 10
PAD_SM = 6
RADIUS = 6


def _round_rect(canvas, x1, y1, x2, y2, r, **kwargs):
    """在 Canvas 上画圆角矩形（用于自定义组件时可选）。"""
    points = [
        x1 + r, y1, x1 + r, y1, x2 - r, y1, x2 - r, y1,
        x2, y1, x2, y1 + r, x2, y1 + r, x2, y2 - r,
        x2, y2 - r, x2, y2, x2 - r, y2, x2 - r, y2,
        x1 + r, y2, x1 + r, y2, x1, y2, x1, y2 - r,
        x1, y2 - r, x1, y1 + r, x1, y1 + r, x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)


def apply_theme(root: tk.Tk):
    """对根窗口应用深色主题与 ttk 样式。"""
    root.configure(bg=BG_DARK)
    style = ttk.Style()
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    # 通用
    style.configure(
        ".",
        background=BG_DARK,
        foreground=FG,
        fieldbackground=BG_INPUT,
        font=FONT_BODY,
    )
    style.configure(
        "TFrame",
        background=BG_DARK,
    )
    style.configure(
        "Card.TFrame",
        background=BG_CARD,
    )
    style.configure(
        "TLabel",
        background=BG_DARK,
        foreground=FG,
        font=FONT_BODY,
    )
    style.configure(
        "Card.TLabel",
        background=BG_CARD,
        foreground=FG,
    )
    # 使用自定义样式名，避免 TLabel.Title / TLabel.Head 在某些主题下被当作 Layout 解析
    style.configure(
        "AppTitle.TLabel",
        background=BG_DARK,
        foreground=ACCENT,
        font=FONT_TITLE,
    )
    style.configure(
        "AppHead.TLabel",
        background=BG_DARK,
        foreground=FG,
        font=FONT_HEAD,
    )
    style.configure(
        "Card.AppTitle.TLabel",
        background=BG_CARD,
        foreground=ACCENT,
        font=FONT_TITLE,
    )
    style.configure(
        "Card.AppHead.TLabel",
        background=BG_CARD,
        foreground=FG,
        font=FONT_HEAD,
    )
    style.configure(
        "TButton",
        font=FONT_BODY,
        padding=(12, 6),
    )
    style.map(
        "TButton",
        background=[("active", BG_INPUT), ("pressed", ACCENT)],
        foreground=[("active", FG)],
    )
    style.configure(
        "Accent.TButton",
        font=FONT_BODY,
        padding=(14, 8),
    )
    style.map(
        "Accent.TButton",
        background=[("active", ACCENT_HOVER), ("pressed", BG_INPUT)],
        foreground=[("active", "black")],
    )
    style.configure(
        "Danger.TButton",
        font=FONT_BODY,
        padding=(12, 6),
    )
    style.map(
        "Danger.TButton",
        background=[("active", "#dc2626"), ("pressed", "#991b1b")],
        foreground=[("active", FG)],
    )
    style.configure(
        "TCombobox",
        fieldbackground=BG_INPUT,
        background=BG_CARD,
        foreground=FG,
        arrowcolor=FG,
        padding=(6, 4),
    )
    style.configure(
        "TCheckbutton",
        background=BG_DARK,
        foreground=FG,
    )
    style.configure(
        "TNotebook",
        background=BG_DARK,
    )
    style.configure(
        "TNotebook.Tab",
        background=BG_CARD,
        foreground=FG,
        padding=(14, 8),
        font=FONT_BODY,
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", BG_INPUT)],  # 选中时稍亮
    )
    style.configure(
        "TProgressbar",
        thickness=12,
        background=BG_INPUT,
        troughcolor=BG_CARD,
    )
    style.configure(
        "Horizontal.TProgressbar",
        troughcolor=BG_CARD,
        background=ACCENT,
    )
    style.configure(
        "TSpinbox",
        fieldbackground=BG_INPUT,
        foreground=FG,
    )


def card(parent, **kwargs):
    """创建一个带背景色的卡片 Frame。"""
    f = ttk.Frame(parent, style="Card.TFrame", padding=PAD, **kwargs)
    return f
