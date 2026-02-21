# -*- coding: utf-8 -*-
"""
视频/摄像头检测与 DQN 调灯：从画面区域统计车辆/目标数量，映射为状态并调用 DQN 输出建议相位。
支持多种检测方法：改进的背景减除法（默认）、YOLO深度学习检测（可选）。
"""
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# 检测方法配置
DETECTION_METHOD_BGSUB = "bgsub"  # 背景减除法（默认，无需额外依赖）
DETECTION_METHOD_YOLO = "yolo"     # YOLO检测（需要安装ultralytics）

# 区域划分：十字路口俯视时 4 个方向对应画面的 4 块区域（上=北，下=南，左=西，右=东）
# 每块区域用 (x_ratio_min, y_ratio_min, x_ratio_max, y_ratio_max)，范围 0~1
DEFAULT_REGIONS = {
    "N": (0.25, 0.0, 0.75, 0.35),
    "S": (0.25, 0.65, 0.75, 1.0),
    "E": (0.65, 0.25, 1.0, 0.75),
    "W": (0.0, 0.25, 0.35, 0.75),
}

# 车道组与方向的对应（用于把 4 个方向计数映射到 12 维排队）
# cross_4arm: N_through_motor, N_left_motor, N_through_nm, S_..., E_..., W_...
APPROACH_SPLIT = {
    "N": [0.45, 0.30, 0.25],  # through_motor, left_motor, through_nm
    "S": [0.45, 0.30, 0.25],
    "E": [0.45, 0.30, 0.25],
    "W": [0.45, 0.30, 0.25],
}


def _count_in_region(mask: np.ndarray, h: int, w: int, region: Tuple[float, float, float, float]) -> int:
    """在二值 mask 上统计某区域内的非零像素块（改进版：更好的轮廓检测和去重）。"""
    x0, y0, x1, y1 = region
    y0i, y1i = int(y0 * h), min(int(y1 * h) + 1, h)
    x0i, x1i = int(x0 * w), min(int(x1 * w) + 1, w)
    roi = mask[y0i:y1i, x0i:x1i]
    if roi.size == 0:
        return 0
    try:
        import cv2
        # 改进的形态学操作：先闭运算连接，再开运算去噪
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        roi_processed = cv2.morphologyEx(roi.astype(np.uint8), cv2.MORPH_CLOSE, kernel_close)
        roi_processed = cv2.morphologyEx(roi_processed, cv2.MORPH_OPEN, kernel_open)
        
        # 使用更精确的轮廓检测
        contours, _ = cv2.findContours(
            roi_processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # 自适应阈值：根据区域大小动态调整最小面积（更宽松，检测更多）
        roi_area = roi.shape[0] * roi.shape[1]
        area_min = max(roi_area // 500, 20)  # 更小的阈值，能检测更多小目标
        area_max = roi_area // 2  # 过滤过大的噪声
        
        # 改进计数：使用面积和长宽比过滤
        valid_count = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area_min <= area <= area_max:
                # 检查长宽比，过滤明显不是车辆的形状
                x, y, w_box, h_box = cv2.boundingRect(c)
                if w_box > 0 and h_box > 0:
                    aspect_ratio = max(w_box, h_box) / max(min(w_box, h_box), 1)
                    # 车辆通常长宽比在1-6之间（更宽松）
                    if 0.5 <= aspect_ratio <= 8.0:
                        valid_count += 1
        
        # 如果轮廓数很少但像素很多，可能是大目标，估算数量
        if valid_count == 0 and np.count_nonzero(roi_processed) > roi_area * 0.1:
            # 基于像素密度估算（每个目标约占用2-5%区域）
            estimated = max(1, int(np.count_nonzero(roi_processed) / (roi_area * 0.03)))
            valid_count = min(estimated, 10)
        
        return min(valid_count, 100)  # 提高上限
    except Exception:
        # 后备方案：基于非零像素密度估算
        nonzero_ratio = np.count_nonzero(roi) / max(roi.size, 1)
        # 假设每个目标占用约0.5%的区域
        return min(int(nonzero_ratio * 200), 100)


def _detect_with_yolo(frame: np.ndarray, model: Any, regions: Dict[str, Tuple[float, float, float, float]], h: int, w: int):
    """
    注意：h和w参数是small的尺寸，但函数内部会对frame进行缩放，需要正确处理坐标映射
    """
    """
    使用YOLO模型检测车辆、行人、非机动车，返回各区域的计数和检测结果列表。
    优化版：降低分辨率、提高置信度阈值、使用半精度推理加速。
    返回: (counts_dict, detections_list)
    detections_list: [{"bbox": (x1,y1,x2,y2), "class": str, "conf": float, "region": str}, ...]
    需要安装: pip install ultralytics
    """
    try:
        import cv2
    except ImportError:
        return {name: 0 for name in regions.keys()}, []
    
    # YOLO检测类别（COCO数据集）
    # 0: person, 1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck
    # 检测所有相关类别：车辆、非机动车、行人
    all_classes = [0, 1, 2, 3, 5, 7]  # person, bicycle, car, motorcycle, bus, truck
    
    # 类别名称映射
    class_names = {
        0: "person",      # 行人
        1: "bicycle",    # 自行车
        2: "car",        # 汽车
        3: "motorcycle", # 摩托车
        5: "bus",        # 公交车
        7: "truck",      # 卡车
    }
    
    # 类别颜色映射（BGR格式）
    class_colors = {
        0: (255, 0, 255),    # 行人 - 洋红色
        1: (0, 255, 255),    # 自行车 - 黄色
        2: (0, 255, 0),      # 汽车 - 绿色
        3: (255, 165, 0),    # 摩托车 - 橙色
        5: (255, 0, 0),      # 公交车 - 蓝色
        7: (0, 0, 255),      # 卡车 - 红色
    }
    
    # 优化：YOLO检测时使用固定640尺寸以提高速度
    # frame已经是small（已经缩放过的），但YOLO内部还会再次缩放
    # 直接使用frame，让YOLO处理缩放
    original_h, original_w = frame.shape[0], frame.shape[1]
    
    # 运行检测
    # 兼容两类模型：
    # - Ultralytics YOLOv8: model 为 ultralytics.YOLO 实例
    # - YOLOv5: 通过 torch.hub.load('ultralytics/yolov5', 'custom', ...) 加载的模型，标记了 _is_v5 = True
    is_v5 = bool(getattr(model, "_is_v5", False))
    results = None
    if not is_v5:
        # YOLOv8 路径：使用较低置信度阈值和更大输入尺寸
        # - conf=0.08：保留更多小目标/俯视车辆
        # - imgsz=960：提高画面细节分辨率
        try:
            results = model(frame, conf=0.08, classes=all_classes, verbose=False, imgsz=960, half=False)
        except TypeError:
            # 某些旧版接口不支持 imgsz/half 参数，退化为最小调用
            results = model(frame)
    else:
        # YOLOv5 路径：hub 模型，一般通过 model.conf / model.iou 控制阈值
        try:
            if hasattr(model, "conf"):
                model.conf = min(getattr(model, "conf", 0.25), 0.1)  # 放宽阈值
            results = model(frame, size=960)
        except TypeError:
            results = model(frame)

    counts = {name: 0 for name in regions.keys()}
    detections = []
    
    if results is None:
        return counts, detections

    if not is_v5:
        # YOLOv8 结果解析
        if len(results) > 0 and getattr(results[0], "boxes", None) is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
        else:
            return counts, detections
    else:
        # YOLOv5 结果解析：results.xyxy[0] -> [x1,y1,x2,y2,conf,cls]
        try:
            import torch
            if isinstance(results, (list, tuple)) and len(results) > 0 and hasattr(results[0], "xyxy"):
                pred = results[0].xyxy[0].cpu().numpy()
            elif hasattr(results, "xyxy"):
                pred = results.xyxy[0].cpu().numpy()
            else:
                return counts, detections
        except Exception:
            return counts, detections

        if pred.size == 0:
            return counts, detections
        boxes = pred[:, :4]
        confidences = pred[:, 4]
        classes = pred[:, 5].astype(int)

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.astype(int)
        # 确保坐标在有效范围内
        x1 = max(0, min(x1, original_w - 1))
        y1 = max(0, min(y1, original_h - 1))
        x2 = max(x1 + 1, min(x2, original_w))
        y2 = max(y1 + 1, min(y2, original_h))
        
        cls_id = int(classes[i]) if i < len(classes) else -1
        conf = float(confidences[i]) if i < len(confidences) else 0.0
        # 计算中心点（相对于原始帧尺寸，用于区域判断）
        center_x = (x1 + x2) / 2.0 / original_w if original_w > 0 else 0.5
        center_y = (y1 + y2) / 2.0 / original_h if original_h > 0 else 0.5
        
        # 判断检测框中心点属于哪个区域
        region_name = None
        for name, (rx0, ry0, rx1, ry1) in regions.items():
            if rx0 <= center_x <= rx1 and ry0 <= center_y <= ry1:
                counts[name] += 1
                region_name = name
                break
        
        # 保存检测结果
        cls_name = class_names.get(cls_id, f"class_{cls_id}")
        detections.append({
            "bbox": (x1, y1, x2, y2),
            "class": cls_name,
            "class_id": cls_id,
            "conf": conf,
            "region": region_name,
            "color": class_colors.get(cls_id, (255, 255, 255))
        })
    
    return counts, detections


def _detect_with_bgsub(
    fg_mask: np.ndarray,
    regions: Dict[str, Tuple[float, float, float, float]],
    h: int,
    w: int,
) -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
    """
    背景减除检测：从前景 mask 提取轮廓外接框，按中心点落入区域进行计数，并返回可视化框列表。
    注意：该方法只能给出“运动目标框”，无法像 YOLO 一样可靠区分车/人/非机动车类别。
    返回: (counts_dict, detections_list)
    detections_list: [{"bbox": (x1,y1,x2,y2), "class": str, "conf": float, "region": str, "color": (b,g,r)}, ...]
    """
    counts = {name: 0 for name in regions.keys()}
    detections: List[Dict[str, Any]] = []
    try:
        import cv2

        if fg_mask is None or fg_mask.size == 0:
            return counts, detections

        # MOG2 启用阴影时，阴影常为 127；只保留强前景（255）以减少误检
        if fg_mask.dtype != np.uint8:
            fg_u8 = fg_mask.astype(np.uint8)
        else:
            fg_u8 = fg_mask
        _, bin_mask = cv2.threshold(fg_u8, 200, 255, cv2.THRESH_BINARY)

        # 轮廓提取（全图一次，避免每个区域重复 findContours）
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame_area = int(h * w)
        area_min = max(frame_area // 5000, 60)  # 较宽松，能框到更多目标
        area_max = max(frame_area // 2, area_min + 1)

        # 为了性能与可视化清晰度，最多绘制一定数量的框（按面积取前 N）
        cand = []
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < area_min or area > area_max:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if bw < 6 or bh < 6:
                continue
            aspect = max(bw, bh) / max(min(bw, bh), 1)
            if aspect < 0.3 or aspect > 10.0:
                continue
            cand.append((area, x, y, bw, bh))

        cand.sort(key=lambda t: t[0], reverse=True)
        cand = cand[:40]

        for _, x, y, bw, bh in cand:
            x1, y1 = int(max(0, x)), int(max(0, y))
            x2, y2 = int(min(w - 1, x + bw)), int(min(h - 1, y + bh))

            cx = ((x1 + x2) / 2.0) / max(w, 1)
            cy = ((y1 + y2) / 2.0) / max(h, 1)
            region_name = None
            for name, (rx0, ry0, rx1, ry1) in regions.items():
                if rx0 <= cx <= rx1 and ry0 <= cy <= ry1:
                    counts[name] += 1
                    region_name = name
                    break

            detections.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "class": "motion",
                    "class_id": -1,
                    "conf": 1.0,
                    "region": region_name,
                    "color": (0, 255, 255),  # 黄色：背景减除目标框
                }
            )
        return counts, detections
    except Exception:
        return counts, detections


def build_state_from_counts(
    counts: Dict[str, float],
    n_lane_groups: int,
    n_phases: int,
    current_phase: int,
    phase_elapsed: float,
    normalize_queue: float = 50.0,
    normalize_delay: float = 60.0,
) -> np.ndarray:
    """
    将 4 个方向的计数 + 当前相位信息 转为与仿真一致的状态向量。
    state_dim = n_lane_groups*2 + n_phases + 1（queues, delays, onehot, elapsed）
    """
    order = ["N", "S", "E", "W"]
    queues = []
    for approach in order:
        c = float(counts.get(approach, 0))
        for ratio in APPROACH_SPLIT.get(approach, [0.33, 0.33, 0.34]):
            queues.append(c * ratio)
    queues = np.array(queues, dtype=np.float32)
    if len(queues) != n_lane_groups:
        queues = np.resize(queues, n_lane_groups)
        queues = queues[:n_lane_groups]
    delays = queues / max(normalize_delay * 0.5, 1.0)
    queues_norm = queues / max(normalize_queue, 1e-6)
    delays_norm = np.clip(delays / max(normalize_delay, 1e-6), 0, 1).astype(np.float32)
    onehot = np.zeros(n_phases, dtype=np.float32)
    onehot[current_phase] = 1.0
    elapsed = np.array([phase_elapsed], dtype=np.float32)
    return np.concatenate([queues_norm, delays_norm, onehot, elapsed]).astype(np.float32)


def run_detection_loop(
    source: Any,
    agent: Any,
    state_dim: int,
    n_phases: int,
    phase_names: List[str],
    stop_event: "threading.Event",
    result_queue: "queue.Queue",
    use_camera: bool,
    min_phase_seconds: float = 5.0,
    target_fps: float = 3.0,
    max_width: int = 640,
    max_height: int = 480,
    inference_every_n: int = 1,
    detection_method: str = DETECTION_METHOD_BGSUB,
    yolo_model_path: Optional[str] = None,
) -> None:
    """
    在调用线程中运行：从 source 读帧，做运动检测得到各区域计数，构建 state，用 agent 选相位。
    target_fps、max_width/height、inference_every_n 用于限速与降分辨率，减轻 CPU/GPU 占用。
    """
    import queue
    import threading
    import cv2

    cap = None
    if use_camera:
        cap = cv2.VideoCapture(int(source) if isinstance(source, (int, str)) else 0)
    else:
        cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        try:
            result_queue.put_nowait(("error", "无法打开视频或摄像头"))
        except Exception:
            pass
        return

    frame_interval = 1.0 / max(target_fps, 0.5) if target_fps else 0
    regions = DEFAULT_REGIONS
    h, w = 0, 0
    current_phase = 0
    phase_change_time = time.time()
    normalize_queue = 50.0
    normalize_delay = 60.0
    frame_index = 0
    
    # 多帧融合：使用滑动窗口平滑计数（优化：减少历史长度以提高响应速度）
    count_history = {"N": [], "S": [], "E": [], "W": []}
    history_size = max(3, int(target_fps * 0.5)) if target_fps else 3  # 约0.5秒的历史，更快响应
    
    # 背景模型预热：减少预热帧数，更快开始检测
    warmup_frames = 5  # 从10帧减少到5帧
    
    # YOLO检测优化：跳过帧检测（每N帧检测一次）
    yolo_skip_frames = 1 if detection_method == DETECTION_METHOD_YOLO else 0  # YOLO每帧检测，但可以调整
    
    # 初始化检测器
    fgbg = None
    yolo_model = None
    backend_label = "BGSUB"
    if detection_method == DETECTION_METHOD_BGSUB:
        # 改进的背景减除参数：更长的历史、更低的阈值（更敏感）
        fgbg = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=25, detectShadows=True)
    elif detection_method == DETECTION_METHOD_YOLO:
        try:
            # 首选 Ultralytics YOLOv8
            from ultralytics import YOLO
            if yolo_model_path and os.path.exists(yolo_model_path):
                try:
                    yolo_model = YOLO(yolo_model_path)
                    setattr(yolo_model, "_is_v5", False)
                    backend_label = "YOLOv8(custom)"
                except Exception:
                    # 若权重为 YOLOv5 老格式，尝试用 YOLOv5 加载
                    import torch
                    yolo_model = torch.hub.load("ultralytics/yolov5", "custom", path=yolo_model_path, source="local")
                    setattr(yolo_model, "_is_v5", True)
                    backend_label = "YOLOv5(custom)"
            else:
                # 使用预训练的YOLOv8n（小模型，速度快）
                yolo_model = YOLO("yolov8n.pt")
                setattr(yolo_model, "_is_v5", False)
                backend_label = "YOLOv8n"
        except ImportError:
            # 如果没有安装ultralytics，尝试仅使用 YOLOv5
            try:
                import torch
                if yolo_model_path and os.path.exists(yolo_model_path):
                    yolo_model = torch.hub.load("ultralytics/yolov5", "custom", path=yolo_model_path, source="local")
                else:
                    yolo_model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
                setattr(yolo_model, "_is_v5", True)
                backend_label = "YOLOv5"
            except Exception:
                # 全部失败则回退到背景减除
                detection_method = DETECTION_METHOD_BGSUB
                fgbg = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=25, detectShadows=True)
                backend_label = "BGSUB"
        except Exception:
            # 其它错误（例如不兼容权重），同样回退到背景减除并在上层提示
            detection_method = DETECTION_METHOD_BGSUB
            fgbg = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=25, detectShadows=True)
            backend_label = "BGSUB"

    # 优化：设置视频读取缓冲区大小，减少延迟
    if not use_camera:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 减少缓冲区，降低延迟
    
    # 初始状态信息：通知前端当前检测后端
    try:
        result_queue.put_nowait(("status", backend_label, 0.0))
    except Exception:
        pass

    try:
        fps_ema = None
        phase_counts = [0 for _ in range(n_phases)]
        while not stop_event.is_set():
            t0 = time.time()
            ret, frame = cap.read()
            if not ret or frame is None:
                if not use_camera:
                    try:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    except Exception:
                        pass
                    continue
                break
            if frame.size == 0:
                continue
            h, w = frame.shape[0], frame.shape[1]
            # 分辨率策略：
            # - YOLO 模式：直接用原始分辨率 small=frame（YOLO 内部会缩放到 imgsz），保证车辆像素足够多
            # - 背景减除模式：根据 max_width/max_height 统一缩放，兼顾速度
            if detection_method == DETECTION_METHOD_YOLO:
                small = frame
            else:
                target_w = min(max_width, w)
                target_h = min(max_height, h)
                if w <= max_width and h <= max_height:
                    small = frame
                else:
                    small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            h_s, w_s = small.shape[0], small.shape[1]
            
            # 背景模型预热：前几帧不计数
            detections = []  # 初始化检测结果列表
            if frame_index < warmup_frames:
                # 预热期间仍然处理背景模型，但不计数
                if detection_method == DETECTION_METHOD_BGSUB and fgbg is not None:
                    blurred = cv2.GaussianBlur(small, (5, 5), 0)
                    fgbg.apply(blurred)  # 只更新背景模型，不计数
                counts = {"N": 0, "S": 0, "E": 0, "W": 0}
            else:
                # 存储检测结果用于绘制
                detections = []
                
                # 根据检测方法选择不同的检测流程
                if detection_method == DETECTION_METHOD_YOLO and yolo_model is not None:
                    # YOLO检测：直接检测车辆、行人、非机动车
                    # 注意：传入small的尺寸，但函数内部会处理缩放
                    raw_counts, detections = _detect_with_yolo(small, yolo_model, regions, h_s, w_s)
                else:
                    # 背景减除法：改进的背景减除
                    blurred = cv2.GaussianBlur(small, (5, 5), 0)
                    fg = fgbg.apply(blurred)
                    
                    # 改进的形态学操作：多级处理
                    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel_close)
                    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel_open)
                    
                    # 检测各区域并返回目标框（轮廓外接框）
                    raw_counts, detections = _detect_with_bgsub(fg, regions, h_s, w_s)
                
                # 多帧融合：使用滑动窗口平滑计数，减少抖动
                counts = {}
                for name in ["N", "S", "E", "W"]:
                    count_history[name].append(raw_counts[name])
                    if len(count_history[name]) > history_size:
                        count_history[name].pop(0)
                    # 使用中位数和均值结合，更稳定
                    if len(count_history[name]) >= 3:
                        sorted_counts = sorted(count_history[name])
                        median = sorted_counts[len(sorted_counts) // 2]
                        mean = sum(count_history[name]) / len(count_history[name])
                        # 中位数权重更高，更抗干扰
                        counts[name] = int(0.7 * median + 0.3 * mean)
                    elif len(count_history[name]) >= 1:
                        counts[name] = raw_counts[name]
                    else:
                        counts[name] = 0
            elapsed = time.time() - phase_change_time
            frame_index += 1
            
            # 优化：减少DQN推理频率，提高播放速度
            # 只在必要时进行DQN推理（每N帧或时间到了）
            dqn_inference_interval = max(2, inference_every_n)  # 至少每2帧推理一次
            if elapsed >= min_phase_seconds and (frame_index % dqn_inference_interval == 0):
                state = build_state_from_counts(
                    counts, 12, n_phases, current_phase, elapsed / max(min_phase_seconds, 1),
                    normalize_queue, normalize_delay,
                )
                if state.size != state_dim:
                    state = np.resize(state, state_dim)
                    state = state[:state_dim].astype(np.float32)
                action = agent.select_action(state, explore=False, action_mask=None)
                current_phase = action
                if 0 <= current_phase < len(phase_counts):
                    phase_counts[current_phase] += 1
                phase_change_time = time.time()
            # 确保phase_name是有效的字符串
            if current_phase < len(phase_names) and phase_names[current_phase]:
                phase_name = str(phase_names[current_phase])
            else:
                phase_name = f"相位{current_phase}"
            
            # 清理phase_name，移除可能导致乱码的字符
            phase_name = phase_name.encode('utf-8', errors='ignore').decode('utf-8')
            
            overlay = small.copy()
            
            # 首先绘制检测到的目标框（车辆、行人、非机动车）
            # 绘制检测到的目标框（车辆、行人、非机动车等）
            # 为了方便你肉眼确认“到底检测到了什么”，这里不再按置信度过滤，全部画出来
            if detections:
                for det in detections:
                    x1, y1, x2, y2 = det["bbox"]
                    cls_name = det["class"]
                    color = det["color"]

                    # 绘制边界框
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

                    # 准备标签文本（类别名）
                    label = cls_name

                    # 计算文本大小
                    (text_w, text_h), baseline = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1
                    )

                    # 绘制标签背景
                    cv2.rectangle(
                        overlay,
                        (x1, max(0, y1 - text_h - 2)),
                        (x1 + text_w + 2, y1),
                        color,
                        -1
                    )

                    # 绘制标签文本
                    cv2.putText(
                        overlay,
                        label,
                        (x1 + 1, max(1, y1 - 1)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 255),
                        1
                    )
            
            # 绘制检测区域和计数（已禁用：用户要求不显示方向框）
            # for name, reg in regions.items():
            #     x0, y0, x1, y1 = reg
            #     x0i, x1i = int(x0 * w_s), int(x1 * w_s)
            #     y0i, y1i = int(y0 * h_s), int(y1 * h_s)
            #     count = int(counts.get(name, 0))
            #     
            #     # 根据检测数量改变颜色：有车辆=绿色，无车辆=灰色
            #     color = (0, 255, 100) if count > 0 else (100, 100, 100)
            #     cv2.rectangle(overlay, (x0i, y0i), (x1i, y1i), color, 2)
            #     
            #     # 显示方向名称和计数（使用英文避免乱码）
            #     direction_map = {"N": "North", "S": "South", "E": "East", "W": "West"}
            #     dir_name = direction_map.get(name, name)
            #     label_text = f"{dir_name}:{count}"
            #     cv2.putText(overlay, label_text, (x0i + 2, y0i + 15),
            #                 cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # 显示相位信息（使用英文避免cv2中文乱码）
            # 将中文相位名映射为英文
            phase_map = {
                "东西直行": "EW-Straight",
                "南北直行": "NS-Straight", 
                "东西左转": "EW-Left",
                "南北左转": "NS-Left",
                "东西右转": "EW-Right",
                "南北右转": "NS-Right",
            }
            phase_display = phase_map.get(phase_name, f"Phase-{current_phase}")
            
            # 绘制相位信息背景（更醒目）
            text_size = cv2.getTextSize(f"Phase: {phase_display}", cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            cv2.rectangle(overlay, (5, 5), (text_size[0] + 15, text_size[1] + 20), (0, 0, 0), -1)
            cv2.putText(overlay, f"Phase: {phase_display}", (10, 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            # 显示总检测数和分类统计
            total_count = sum(counts.values())
            if detections:
                # 统计各类别数量
                class_counts = {}
                for det in detections:
                    cls = det["class"]
                    class_counts[cls] = class_counts.get(cls, 0) + 1
                
                # 显示分类统计 + YOLO 调试信息
                stats_y = h_s - 10
                stats_text = f"Total: {total_count} | Dets: {len(detections)}"
                cv2.putText(overlay, stats_text, (10, stats_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                # 显示各类别数量（如果有）
                if class_counts:
                    detail_y = stats_y - 20
                    detail_parts = []
                    for cls, cnt in sorted(class_counts.items()):
                        detail_parts.append(f"{cls}:{cnt}")
                    detail_text = " | ".join(detail_parts[:4])  # 最多显示4个类别
                    cv2.putText(overlay, detail_text, (10, detail_y), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            else:
                # 背景减除法：只显示总数
                total_text = f"Total: {total_count} | Dets: 0"
                cv2.putText(overlay, total_text, (10, h_s - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # 计算 FPS（指数移动平均），并周期性上报
            dt = time.time() - t0
            if dt > 0:
                inst_fps = 1.0 / dt
                if fps_ema is None:
                    fps_ema = inst_fps
                else:
                    fps_ema = 0.8 * fps_ema + 0.2 * inst_fps
                if frame_index % 10 == 0:
                    try:
                        result_queue.put_nowait(("status", backend_label, float(fps_ema)))
                    except Exception:
                        pass

            # 优化：非阻塞方式发送帧，如果队列满了就跳过，保持流畅
            try:
                result_queue.put_nowait(("frame", overlay, current_phase, phase_name, dict(counts), detections))
            except queue.Full:
                try:
                    result_queue.get_nowait()
                    result_queue.put_nowait(("frame", overlay, current_phase, phase_name, dict(counts), detections))
                except queue.Empty:
                    pass
            # 实时上报相位使用统计（每 5 帧更新一次，便于界面实时显示）
            if frame_index % 5 == 0:
                try:
                    result_queue.put_nowait(("phase_stats", list(phase_counts), phase_names))
                except Exception:
                    pass
            
            # 优化：动态调整帧间隔，确保流畅播放
            if frame_interval > 0:
                elapsed_frame = time.time() - t0
                sleep_time = max(0, frame_interval - elapsed_frame)
                if sleep_time > 0.001:  # 减少最小sleep时间
                    time.sleep(sleep_time)
    finally:
        cap.release()
    try:
        result_queue.put_nowait(("done", None))
    except Exception:
        pass
