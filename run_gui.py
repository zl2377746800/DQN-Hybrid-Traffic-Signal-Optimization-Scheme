# -*- coding: utf-8 -*-
"""
启动桌面界面（非 Web）。在项目根目录执行: python run_gui.py
优先使用 CustomTkinter 美化界面；未安装时回退到 Tkinter 版。
"""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

try:
    import numpy as np
    ver = np.__version__.split(".")[:2]
    if len(ver) >= 2 and int(ver[0]) >= 2:
        print("提示: 当前 NumPy 为 " + np.__version__ + "，实时检测需 NumPy 1.x。", file=sys.stderr)
        print('请执行: pip install "numpy<2" 后再使用「实时检测与调灯」功能。', file=sys.stderr)
except Exception:
    pass

def main():
    try:
        from gui.app_ctk import main as main_ctk
        main_ctk()
    except ImportError:
        from gui.app import main as main_tk
        main_tk()

if __name__ == "__main__":
    main()
