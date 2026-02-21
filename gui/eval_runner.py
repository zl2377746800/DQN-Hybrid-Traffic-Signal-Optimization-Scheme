"""
供桌面界面调用的评估逻辑：在后台线程中运行，通过 queue 上报结果。
"""
from typing import Any, Dict, Optional

from env.config_loader import load_train_config, load_intersection_config
from env.sim_env import SimTrafficEnv
from agent.dqn import DQNAgent


def run_evaluation(
    checkpoint_path: str,
    config_path: Optional[str],
    num_episodes: int,
    seed: int,
    log_queue: "queue.Queue",
    stop_event: "threading.Event",
) -> Optional[Dict[str, float]]:
    """
    在调用线程中执行评估；将日志放入 log_queue，最后将结果字典放入 log_queue（key 为 __result__）。
    若 stop_event 被设置则提前结束并返回 None。
    """
    import queue
    import threading

    def put(msg: str) -> None:
        try:
            log_queue.put_nowait(msg)
        except Exception:
            pass

    try:
        put("正在加载配置与环境…")
        train_cfg = load_train_config(config_path)
        intersection_name = train_cfg.get("intersection", "intersection/cross_4arm.yaml")
        env = SimTrafficEnv(
            intersection_name=intersection_name,
            train_config=train_cfg,
            arrival_rate_per_lane_group=train_cfg.get("arrival_rate_per_lane_group", 0.15),
            step_seconds=train_cfg.get("step_seconds", 5),
            seed=seed,
        )
        # 加载相位名称，用于界面显示
        inter_cfg = load_intersection_config(intersection_name)
        phase_names = [p.get("name", f"相位{p.get('id', i)}") for i, p in enumerate(inter_cfg.get("phases", []))]
        agent = DQNAgent(
            state_dim=env.state_dim,
            n_actions=env.n_actions,
            hidden_dims=train_cfg.get("network", {}).get("hidden_dims", [128, 128]),
            learning_rate=0.0005,
            gamma=0.99,
            buffer_size=1000,
            batch_size=32,
            seed=seed,
        )
        put(f"正在加载模型: {checkpoint_path}")
        agent.load(checkpoint_path)
        put(f"开始评估，共 {num_episodes} 个 episode…")

        total_reward_sum = 0.0
        motor_queue_sum = 0.0
        non_motor_queue_sum = 0.0
        motor_delay_sum = 0.0
        non_motor_delay_sum = 0.0
        step_count = 0

        # 相位使用统计（DQN）
        phase_counts = [0 for _ in range(env.n_actions)]

        # 基线策略：简单轮询相位（在满足最小绿灯约束时切换到下一相位），用于对比 DQN 效果
        baseline_total_reward = 0.0
        baseline_motor_q = 0.0
        baseline_nm_q = 0.0
        baseline_motor_d = 0.0
        baseline_nm_d = 0.0
        baseline_step_count = 0
        baseline_phase_counts = [0 for _ in range(env.n_actions)]

        for ep in range(num_episodes):
            if stop_event.is_set():
                put("评估已由用户停止。")
                return None
            state, info = env.reset(seed=seed + ep)
            ep_reward = 0.0
            ep_motor_q = 0.0
            ep_nm_q = 0.0
            ep_motor_d = 0.0
            ep_nm_d = 0.0
            ep_steps = 0
            while True:
                mask = env.get_action_mask()
                action = agent.select_action(state, explore=False, action_mask=mask)
                if 0 <= action < len(phase_counts):
                    phase_counts[action] += 1
                next_state, reward, terminated, truncated, info = env.step(action)
                ep_reward += reward
                ep_motor_q += info.get("motor_queue", 0.0)
                ep_nm_q += info.get("non_motor_queue", 0.0)
                ep_motor_d += info.get("motor_delay", 0.0)
                ep_nm_d += info.get("non_motor_delay", 0.0)
                step_count += 1
                ep_steps += 1
                state = next_state
                if terminated or truncated:
                    break
            total_reward_sum += ep_reward
            motor_queue_sum += ep_motor_q
            non_motor_queue_sum += ep_nm_q
            motor_delay_sum += ep_motor_d
            non_motor_delay_sum += ep_nm_d
            # 单个 episode 指标（用于 GUI 画图）
            try:
                if ep_steps > 0:
                    ep_msg = (
                        "__episode__",
                        ep + 1,
                        num_episodes,
                        float(ep_reward),
                        float(ep_motor_q / ep_steps),
                        float(ep_nm_q / ep_steps),
                        float(ep_motor_d / ep_steps),
                        float(ep_nm_d / ep_steps),
                    )
                    log_queue.put_nowait(ep_msg)
            except Exception:
                pass
            put(f"  episode {ep + 1}/{num_episodes} 完成")

        # 评估基线策略（与 DQN 使用相同的环境配置）
        put("开始评估基线策略（轮询相位）…")
        for ep in range(num_episodes):
            if stop_event.is_set():
                put("评估已由用户停止。")
                return None
            base_env = SimTrafficEnv(
                intersection_name=train_cfg.get("intersection", "intersection/cross_4arm.yaml"),
                train_config=train_cfg,
                arrival_rate_per_lane_group=train_cfg.get("arrival_rate_per_lane_group", 0.15),
                step_seconds=train_cfg.get("step_seconds", 5),
                seed=seed + 10000 + ep,
            )
            state, info = base_env.reset(seed=seed + 10000 + ep)
            ep_reward = 0.0
            ep_mq = ep_nmq = ep_md = ep_nmd = 0.0
            ep_steps = 0
            current_phase = 0
            while True:
                mask = base_env.get_action_mask()
                # 若当前相位不可切换，则保持；否则轮询到下一个可用相位
                if mask[current_phase] < 0.5:
                    for k in range(base_env.n_actions):
                        cand = (current_phase + 1 + k) % base_env.n_actions
                        if mask[cand] >= 0.5:
                            current_phase = cand
                            break
                action = current_phase
                next_state, reward, terminated, truncated, info = base_env.step(action)
                ep_reward += reward
                ep_mq += info.get("motor_queue", 0.0)
                ep_nmq += info.get("non_motor_queue", 0.0)
                ep_md += info.get("motor_delay", 0.0)
                ep_nmd += info.get("non_motor_delay", 0.0)
                ep_steps += 1
                state = next_state
                if terminated or truncated:
                    break
            baseline_total_reward += ep_reward
            baseline_motor_q += ep_mq
            baseline_nm_q += ep_nmq
            baseline_motor_d += ep_md
            baseline_nm_d += ep_nmd
            baseline_step_count += ep_steps
            if 0 <= current_phase < len(baseline_phase_counts):
                baseline_phase_counts[current_phase] += ep_steps

        n = num_episodes
        steps = step_count
        b_steps = max(baseline_step_count, 1)
        result = {
            "episodes": n,
            "total_steps": steps,
            "mean_reward": total_reward_sum / max(n, 1),
            "mean_motor_queue": motor_queue_sum / max(steps, 1),
            "mean_non_motor_queue": non_motor_queue_sum / max(steps, 1),
            "mean_motor_delay": motor_delay_sum / max(steps, 1),
            "mean_non_motor_delay": non_motor_delay_sum / max(steps, 1),
            "baseline_mean_reward": baseline_total_reward / max(n, 1),
            "baseline_mean_motor_queue": baseline_motor_q / b_steps,
            "baseline_mean_non_motor_queue": baseline_nm_q / b_steps,
            "baseline_mean_motor_delay": baseline_motor_d / b_steps,
            "baseline_mean_non_motor_delay": baseline_nm_d / b_steps,
            "phase_counts": phase_counts,
            "baseline_phase_counts": baseline_phase_counts,
            "phase_names": phase_names,
        }
        put("评估完成。")
        try:
            log_queue.put_nowait(("__result__", result))
        except Exception:
            pass
        return result
    except Exception as e:
        put(f"评估出错: {e}")
        import traceback
        put(traceback.format_exc())
        return None
