# -*- coding: utf-8 -*-
"""
根据本机 CPU/GPU 自动选择性能档位，限制线程与负载，避免占满资源。
"""
import os
from typing import Any, Dict, Optional

# 档位: low=省电/低配, medium=平衡, high=高性能
MODE_LOW = "low"
MODE_MEDIUM = "medium"
MODE_HIGH = "high"
MODE_AUTO = "auto"


def _cpu_count() -> int:
    try:
        return os.cpu_count() or 4
    except Exception:
        return 4


def _gpu_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _gpu_memory_mb() -> Optional[float]:
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
    except Exception:
        return None


def detect_tier(mode: str = MODE_AUTO) -> str:
    """
    根据 mode 或自动检测返回档位: low, medium, high。
    auto: CPU<=4 或无 GPU 或 GPU<2GB -> low; CPU<=8 或 GPU<4GB -> medium; 否则 high。
    """
    if mode and mode != MODE_AUTO:
        return mode
    ncpu = _cpu_count()
    gpu_ok = _gpu_available()
    gpu_mb = _gpu_memory_mb()
    if not gpu_ok or (gpu_mb is not None and gpu_mb < 2000):
        return MODE_LOW
    if ncpu <= 4 or (gpu_mb is not None and gpu_mb < 4000):
        return MODE_LOW
    if ncpu <= 8 or (gpu_mb is not None and gpu_mb < 6000):
        return MODE_MEDIUM
    return MODE_HIGH


def get_torch_num_threads(mode: str = MODE_AUTO) -> int:
    """限制 PyTorch 使用的 CPU 线程数，避免占满。"""
    tier = detect_tier(mode)
    ncpu = _cpu_count()
    if tier == MODE_LOW:
        return min(2, ncpu)
    if tier == MODE_MEDIUM:
        return min(4, ncpu)
    return min(8, max(4, ncpu // 2))


def apply_torch_threads(mode: str = MODE_AUTO) -> None:
    """在训练/推理前调用，限制 PyTorch 线程。"""
    try:
        import torch
        n = get_torch_num_threads(mode)
        torch.set_num_threads(n)
    except Exception:
        pass


def get_device_for_training(mode: str = MODE_AUTO) -> str:
    """训练时使用的设备。low 强制 CPU 以减轻负载；medium/high 用 GPU（若有）。"""
    tier = detect_tier(mode)
    if tier == MODE_LOW:
        return "cpu"
    if _gpu_available():
        return "cuda"
    return "cpu"


def get_device_for_detection(mode: str = MODE_AUTO) -> str:
    """实时检测时建议用 CPU，避免与训练或其它程序抢 GPU。"""
    tier = detect_tier(mode)
    if tier == MODE_HIGH and _gpu_available():
        return "cuda"
    return "cpu"


def get_training_limits(
    mode: str = MODE_AUTO,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    返回训练用的 batch_size, buffer_size, hidden_dims 等建议上限。
    config 为 train_cfg，可从中读 resource.mode；返回可覆盖的字段。
    """
    cfg = config or {}
    res = cfg.get("resource", {})
    m = res.get("mode", MODE_AUTO)
    tier = detect_tier(m)
    base = {
        "batch_size": 64,
        "buffer_size": 50000,
        "hidden_dims": [128, 128],
    }
    if tier == MODE_LOW:
        return {
            "batch_size": min(24, res.get("batch_size", base["batch_size"])),
            "buffer_size": min(15000, res.get("buffer_size", base["buffer_size"])),
            "hidden_dims": res.get("hidden_dims") or [64, 64],
        }
    if tier == MODE_MEDIUM:
        return {
            "batch_size": min(48, res.get("batch_size", base["batch_size"])),
            "buffer_size": min(35000, res.get("buffer_size", base["buffer_size"])),
            "hidden_dims": res.get("hidden_dims") or [96, 96],
        }
    return {
        "batch_size": res.get("batch_size", base["batch_size"]),
        "buffer_size": res.get("buffer_size", base["buffer_size"]),
        "hidden_dims": res.get("hidden_dims", base["hidden_dims"]),
    }


def get_detection_limits(mode: str = MODE_AUTO) -> Dict[str, Any]:
    """
    返回实时检测用的 target_fps, max_width, max_height, inference_every_n。
    优化：提高默认FPS和分辨率，提升检测速度和效果。
    """
    tier = detect_tier(mode)
    if tier == MODE_LOW:
        return {"target_fps": 3.0, "max_width": 640, "max_height": 480, "inference_every_n": 2}  # 提升低性能模式
    if tier == MODE_MEDIUM:
        return {"target_fps": 8.0, "max_width": 800, "max_height": 600, "inference_every_n": 1}  # 提升中等性能模式
    return {"target_fps": 15.0, "max_width": 960, "max_height": 720, "inference_every_n": 1}  # 高性能模式：更高FPS和分辨率


def get_current_mode_from_config(config: Optional[Dict[str, Any]] = None) -> str:
    """从配置中读取 resource.mode，供各模块统一使用。"""
    if not config:
        return MODE_AUTO
    return config.get("resource", {}).get("mode", MODE_AUTO)
