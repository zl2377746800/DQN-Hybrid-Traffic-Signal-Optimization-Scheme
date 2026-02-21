# -*- coding: utf-8 -*-
"""
自动将 data 目录下的数据集转换为训练用 traffic.csv。
支持：
  1) BIT-Vehicle：读取 VehicleInfo.mat，按每张图的车辆数生成每步到达并分配到 12 个车道组。
  2) 其他 CSV：根据列名或顺序映射到路口车道组，输出统一格式。
运行方式：在项目根目录执行  python data/convert_to_traffic_csv.py
"""
from __future__ import annotations

import csv
import os
import sys
from typing import Any, Dict, List, Optional

# 项目根目录
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# 十字路口 12 个车道组 ID（与 cross_4arm.yaml 一致）
DEFAULT_LANE_GROUP_IDS = [
    "N_through_motor", "N_left_motor", "N_through_nm",
    "S_through_motor", "S_left_motor", "S_through_nm",
    "E_through_motor", "E_left_motor", "E_through_nm",
    "W_through_motor", "W_left_motor", "W_through_nm",
]

# 常见中文/别名到标准 ID 的映射（便于自动识别你的 CSV 列名）
COLUMN_ALIASES: Dict[str, str] = {}
for lg in DEFAULT_LANE_GROUP_IDS:
    COLUMN_ALIASES[lg] = lg
    COLUMN_ALIASES[lg.replace("_", "")] = lg
# 可在此增加：COLUMN_ALIASES["北直机动车"] = "N_through_motor" 等


def _get_lane_group_ids_from_config() -> List[str]:
    try:
        from env.config_loader import load_intersection_config
        from env.config_loader import load_train_config
        train_cfg = load_train_config()
        name = train_cfg.get("intersection", "intersection/cross_4arm.yaml")
        inter = load_intersection_config(name)
        return [lg["id"] for lg in inter["lane_groups"]]
    except Exception:
        return DEFAULT_LANE_GROUP_IDS


def convert_bitvehicle_mat(
    mat_path: str,
    out_path: str,
    lane_group_ids: List[str],
    steps_per_episode: int = 200,
    rng: Optional[Any] = None,
) -> bool:
    """
    读取 BIT-Vehicle 的 VehicleInfo.mat，每张图对应一步，将 nvehicles 分配到各车道组，写出 CSV。
    """
    try:
        import numpy as np
        from scipy.io import loadmat
    except ImportError:
        print("需要 scipy 才能读取 .mat，请执行: pip install scipy")
        return False

    if not os.path.isfile(mat_path):
        print(f"未找到: {mat_path}")
        return False

    try:
        raw = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    except Exception as e:
        print(f"读取 .mat 失败: {e}")
        return False

    vi = raw.get("VehicleInfo")
    if vi is None:
        for k in list(raw.keys()):
            if "vehicle" in k.lower() and not k.startswith("__"):
                vi = raw[k]
                break
    if vi is None:
        print("未在 .mat 中找到 VehicleInfo 或类似变量")
        return False

    nvehicles_list: List[int] = []
    arr = np.atleast_1d(vi)
    if arr.ndim == 2:
        arr = arr.ravel()
    for i in range(len(arr)):
        rec = arr.flat[i] if hasattr(arr, "flat") else arr[i]
        n = 0
        try:
            if hasattr(rec, "nvehicles"):
                v = rec.nvehicles
                n = int(np.asarray(v).ravel()[0]) if not np.isscalar(v) else int(v)
            else:
                n = int(getattr(rec, "nvehicles", 0))
        except (TypeError, ValueError, IndexError):
            pass
        nvehicles_list.append(max(0, n))

    if rng is None:
        import numpy as np
        rng = np.random.default_rng(42)

    n_lg = len(lane_group_ids)
    rows: List[Dict[str, Any]] = []
    step_in_ep = 0
    episode = 0
    for nv in nvehicles_list:
        # 将 nv 辆车随机分配到 n_lg 个车道组（非负整数，和为 nv）
        if nv == 0:
            counts = [0] * n_lg
        else:
            probs = rng.random(n_lg)
            probs /= probs.sum()
            counts = list(rng.multinomial(nv, probs))
        row: Dict[str, Any] = {"episode": episode, "step": step_in_ep}
        for j, lg_id in enumerate(lane_group_ids):
            row[lg_id] = counts[j]
        rows.append(row)
        step_in_ep += 1
        if step_in_ep >= steps_per_episode:
            step_in_ep = 0
            episode += 1

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "step"] + lane_group_ids)
        w.writeheader()
        w.writerows(rows)
    print(f"已从 BIT-Vehicle 生成 {len(rows)} 行 → {out_path}")
    return True


def _normalize_header(name: str) -> str:
    return name.strip().replace(" ", "").replace("－", "-").replace("—", "-")


def convert_generic_csv(
    csv_path: str,
    out_path: str,
    lane_group_ids: List[str],
    episode_column: Optional[str] = None,
    step_column: Optional[str] = None,
) -> bool:
    """
    将任意 CSV 转为标准格式：自动匹配列名（含别名），多余列忽略，缺失列填 0。
    """
    if not os.path.isfile(csv_path):
        print(f"未找到: {csv_path}")
        return False

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
    if not fieldnames:
        print("CSV 无表头")
        return False

    # 列名规范化便于匹配
    norm_to_orig: Dict[str, str] = {}
    for h in fieldnames:
        norm_to_orig[_normalize_header(h)] = h

    # 确定 episode / step 列
    ep_col = episode_column or ("episode" if "episode" in fieldnames else None)
    if not ep_col and _normalize_header("episode") in norm_to_orig:
        ep_col = norm_to_orig[_normalize_header("episode")]
    st_col = step_column or ("step" if "step" in fieldnames else None)
    if not st_col and _normalize_header("step") in norm_to_orig:
        st_col = norm_to_orig[_normalize_header("step")]

    # 为每个 lane_group_id 找对应列
    lg_to_col: Dict[str, Optional[str]] = {}
    for lg_id in lane_group_ids:
        if lg_id in fieldnames:
            lg_to_col[lg_id] = lg_id
            continue
        n = _normalize_header(lg_id)
        if n in norm_to_orig:
            lg_to_col[lg_id] = norm_to_orig[n]
            continue
        lg_to_col[lg_id] = COLUMN_ALIASES.get(lg_id) or None
        if lg_to_col[lg_id] and lg_to_col[lg_id] not in fieldnames:
            lg_to_col[lg_id] = None
    # 若未匹配到车道组列名，尝试按数字列 1~12 顺序对应
    def _try_int(s: str) -> int:
        s = s.strip().replace(" ", "")
        try:
            return int(s)
        except ValueError:
            return -1
    other_cols = [c for c in fieldnames if c != ep_col and c != st_col]
    numeric_candidates = [c for c in other_cols if _try_int(c) >= 0]
    if len(numeric_candidates) >= len(lane_group_ids) and not any(lg_to_col.get(lg) for lg in lane_group_ids):
        numeric_candidates.sort(key=_try_int)
        for i, lg_id in enumerate(lane_group_ids):
            if i < len(numeric_candidates):
                lg_to_col[lg_id] = numeric_candidates[i]

    out_rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep = int(float(row.get(ep_col or "episode", 0))) if ep_col else 0
            st = int(float(row.get(st_col or "step", len(out_rows)))) if st_col else len(out_rows)
            out_row: Dict[str, Any] = {"episode": ep, "step": st}
            for lg_id in lane_group_ids:
                col = lg_to_col.get(lg_id)
                if col and col in row:
                    try:
                        out_row[lg_id] = max(0, int(float(row[col])))
                    except (ValueError, TypeError):
                        out_row[lg_id] = 0
                else:
                    out_row[lg_id] = 0
            out_rows.append(out_row)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "step"] + lane_group_ids)
        w.writeheader()
        w.writerows(out_rows)
    print(f"已从 CSV 转换 {len(out_rows)} 行 → {out_path}")
    return True


def run_auto_convert(
    data_dir: Optional[str] = None,
    out_path: Optional[str] = None,
) -> Optional[str]:
    """
    自动检测 data 目录下的数据集（BIT-Vehicle .mat 或其它 CSV）并转换为 traffic.csv。
    成功返回生成的 CSV 绝对路径，失败返回 None。
    """
    data_dir = data_dir or os.path.join(ROOT, "data")
    out_path = out_path or os.path.join(data_dir, "traffic.csv")
    lane_group_ids = _get_lane_group_ids_from_config()

    mat_path = os.path.join(data_dir, "BITVehicle_Dataset", "VehicleInfo.mat")
    if os.path.isfile(mat_path):
        if convert_bitvehicle_mat(mat_path, out_path, lane_group_ids):
            return os.path.abspath(out_path)

    skip = {"traffic_sample.csv", "traffic.csv"}
    for name in os.listdir(data_dir or "."):
        if not name.lower().endswith(".csv") or name in skip:
            continue
        cand = os.path.join(data_dir, name)
        if os.path.isfile(cand):
            if convert_generic_csv(cand, out_path, lane_group_ids):
                return os.path.abspath(out_path)
    return None


def main() -> None:
    data_dir = os.path.join(ROOT, "data")
    out_path = os.path.join(data_dir, "traffic.csv")
    result = run_auto_convert(data_dir=data_dir, out_path=out_path)
    if result:
        return
    bit_dir = os.path.join(data_dir, "BITVehicle_Dataset")
    if os.path.isdir(bit_dir) and not os.path.isfile(os.path.join(bit_dir, "VehicleInfo.mat")):
        print("检测到 data/BITVehicle_Dataset，但未找到 VehicleInfo.mat，请将 .mat 放入该目录后重新运行本脚本。")
    else:
        print("未在 data/ 下找到 VehicleInfo.mat 或可转换的 CSV。请放入数据后重试。")
    sys.exit(1)


if __name__ == "__main__":
    main()
