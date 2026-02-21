#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证数据集质量"""
import csv
import os

def verify_dataset(csv_path="data/traffic.csv"):
    """验证数据集"""
    if not os.path.exists(csv_path):
        print(f"[ERROR] 文件不存在: {csv_path}")
        return False
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    if not rows:
        print("[ERROR] 数据集为空")
        return False
    
    print(f"[OK] 总行数: {len(rows)}")
    
    # 检查列
    fieldnames = reader.fieldnames
    required_cols = ['episode', 'step'] + [
        'N_through_motor', 'N_left_motor', 'N_through_nm',
        'S_through_motor', 'S_left_motor', 'S_through_nm',
        'E_through_motor', 'E_left_motor', 'E_through_nm',
        'W_through_motor', 'W_left_motor', 'W_through_nm',
    ]
    missing = [c for c in required_cols if c not in fieldnames]
    if missing:
        print(f"[ERROR] 缺少列: {missing}")
        return False
    print(f"[OK] 所有必需列都存在")
    
    # 统计信息
    episodes = set(r['episode'] for r in rows)
    print(f"[OK] Episode 数: {len(episodes)}")
    
    # 检查非零值
    lane_groups = [c for c in fieldnames if c not in ['episode', 'step']]
    total_vehicles = 0
    non_zero_rows = 0
    for row in rows:
        row_total = sum(int(row.get(lg, 0) or 0) for lg in lane_groups)
        total_vehicles += row_total
        if row_total > 0:
            non_zero_rows += 1
    
    print(f"[OK] 总车辆数: {total_vehicles}")
    print(f"[OK] 有车辆的行数: {non_zero_rows} / {len(rows)} ({100*non_zero_rows/len(rows):.1f}%)")
    
    # 显示一些示例
    print("\n数据示例:")
    for i in [0, len(rows)//4, len(rows)//2, len(rows)*3//4, len(rows)-1]:
        if i < len(rows):
            row = rows[i]
            vehicles = sum(int(row.get(lg, 0) or 0) for lg in lane_groups)
            print(f"  Episode {row['episode']}, Step {row['step']}: {vehicles} 辆车")
    
    return True

if __name__ == "__main__":
    print("验证数据集...\n")
    if verify_dataset():
        print("\n[SUCCESS] 数据集验证通过！可以开始训练了。")
    else:
        print("\n[ERROR] 数据集验证失败，请检查数据。")
