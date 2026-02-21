"""
环境自检脚本：用于快速确认运行所需依赖与关键能力是否就绪。

用法（项目根目录）：
  python health_check.py
"""

from __future__ import annotations

import platform
import sys


def _check_import(name: str):
    try:
        mod = __import__(name)
        ver = getattr(mod, "__version__", None)
        return True, ver
    except Exception as e:
        return False, str(e)


def main() -> int:
    print("=== System ===")
    print("python :", sys.version.replace("\n", " "))
    print("os     :", platform.platform())
    print()

    checks = [
        ("numpy", "numpy"),
        ("yaml", "PyYAML (import yaml)"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("cv2", "opencv-python (import cv2)"),
        ("PIL", "Pillow (import PIL)"),
        ("customtkinter", "customtkinter"),
        ("ultralytics", "ultralytics"),
    ]

    print("=== Imports ===")
    ok_all = True
    for mod_name, label in checks:
        ok, info = _check_import(mod_name)
        ok_all = ok_all and ok
        if ok:
            print(f"[OK]  {label}  version={info}")
        else:
            print(f"[FAIL]{label}  err={info}")
    print()

    # numpy < 2
    try:
        import numpy as np

        major = int(np.__version__.split(".")[0])
        if major >= 2:
            ok_all = False
            print('[FAIL] numpy 需要 < 2（OpenCV 兼容要求），请执行: pip install "numpy<2"')
        else:
            print("[OK]  numpy<2")
    except Exception:
        pass
    print()

    # torch cuda
    try:
        import torch

        print("=== Torch ===")
        print("torch cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            try:
                print("cuda device:", torch.cuda.get_device_name(0))
            except Exception:
                pass
        print()
    except Exception:
        pass

    if ok_all:
        print("✅ 环境自检通过：可以运行 GUI / 训练 / 检测。")
        return 0
    print("❌ 环境自检未通过：请按上方 FAIL 提示安装/修复依赖。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

