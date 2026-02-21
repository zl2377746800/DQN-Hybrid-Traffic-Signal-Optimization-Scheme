"""
供桌面界面调用的训练逻辑：在后台线程中运行，通过 queue 上报日志与进度，支持停止。
根据 resource.mode 自动限制线程与负载，避免占满 CPU/GPU。
"""
import os
from typing import Any, Callable, Optional

from env.config_loader import load_train_config
from env.sim_env import SimTrafficEnv
from agent.dqn import DQNAgent

try:
    from utils.resource_profile import (
        apply_torch_threads,
        get_device_for_training,
        get_training_limits,
        get_current_mode_from_config,
    )
except ImportError:
    def apply_torch_threads(_=None): pass
    def get_device_for_training(_=None): return "cuda"
    def get_training_limits(mode=None, config=None): return {}
    def get_current_mode_from_config(c=None): return "auto"


def run_training(
    config_path: Optional[str],
    log_queue: "queue.Queue",
    stop_event: "threading.Event",
    progress_callback: Optional[Callable[[int, int], None]] = None,
    mode_override: Optional[str] = None,
) -> None:
    """
    在调用线程中执行训练循环；将日志行放入 log_queue，并检查 stop_event。
    根据本机配置自动限制 PyTorch 线程、设备与 batch/buffer，避免资源占满。
    """
    import queue
    import threading

    def put(msg: str) -> None:
        try:
            log_queue.put_nowait(msg)
        except Exception:
            pass

    train_cfg = load_train_config(config_path)
    out_cfg = train_cfg.get("output", {})
    checkpoint_dir = out_cfg.get("checkpoint_dir", "checkpoints")
    log_interval = out_cfg.get("log_interval", 500)
    eval_interval = out_cfg.get("eval_interval", 5000)
    save_interval = out_cfg.get("save_interval", 10000)
    os.makedirs(checkpoint_dir, exist_ok=True)
    seed = train_cfg.get("training", {}).get("seed", 42)

    mode = mode_override if mode_override else get_current_mode_from_config(train_cfg)
    apply_torch_threads(mode)
    device = get_device_for_training(mode)
    limits = get_training_limits(mode, train_cfg)
    tc = train_cfg.get("training", {})
    nc = train_cfg.get("network", {})
    batch_size = limits.get("batch_size") or tc.get("batch_size", 64)
    buffer_size = limits.get("buffer_size") or tc.get("buffer_size", 50000)
    hidden_dims = limits.get("hidden_dims") or nc.get("hidden_dims", [128, 128])
    put(f"性能档位: {mode}，设备: {device}，batch={batch_size} buffer={buffer_size}")

    put("正在创建环境与智能体…")
    env = SimTrafficEnv(
        intersection_name=train_cfg.get("intersection", "intersection/cross_4arm.yaml"),
        train_config=train_cfg,
        arrival_rate_per_lane_group=train_cfg.get("arrival_rate_per_lane_group", 0.15),
        step_seconds=train_cfg.get("step_seconds", 5),
        seed=seed,
    )
    agent = DQNAgent(
        state_dim=env.state_dim,
        n_actions=env.n_actions,
        hidden_dims=hidden_dims,
        learning_rate=tc.get("learning_rate", 0.0005),
        gamma=tc.get("gamma", 0.99),
        buffer_size=buffer_size,
        batch_size=batch_size,
        target_update_freq=tc.get("target_update_freq", 100),
        double_dqn=tc.get("double_dqn", True),
        grad_clip_norm=tc.get("grad_clip_norm", 10.0),
        tau=tc.get("tau", None),
        epsilon_start=tc.get("epsilon_start", 1.0),
        epsilon_end=tc.get("epsilon_end", 0.05),
        epsilon_decay_steps=tc.get("epsilon_decay_steps", 20000),
        seed=seed,
        device=device,
    )
    total_steps = tc.get("total_steps", 100000)
    put(f"总步数: {total_steps}，开始训练…")

    def eval_policy(num_episodes: int = 3, base_seed: int = 123) -> dict:
        e = SimTrafficEnv(
            intersection_name=train_cfg.get("intersection", "intersection/cross_4arm.yaml"),
            train_config=train_cfg,
            arrival_rate_per_lane_group=train_cfg.get("arrival_rate_per_lane_group", 0.15),
            step_seconds=train_cfg.get("step_seconds", 5),
            seed=base_seed,
        )
        total_reward = 0.0
        motor_q = nm_q = motor_d = nm_d = 0.0
        steps = 0
        for ep in range(num_episodes):
            s, _ = e.reset(seed=base_seed + ep)
            while True:
                mask = e.get_action_mask()
                a = agent.select_action(s, explore=False, action_mask=mask)
                ns, r, terminated, truncated, info = e.step(a)
                total_reward += r
                motor_q += info.get("motor_queue", 0.0)
                nm_q += info.get("non_motor_queue", 0.0)
                motor_d += info.get("motor_delay", 0.0)
                nm_d += info.get("non_motor_delay", 0.0)
                steps += 1
                s = ns
                if terminated or truncated:
                    break
        return {
            "mean_reward": total_reward / max(num_episodes, 1),
            "motor_queue_per_step": motor_q / max(steps, 1),
            "non_motor_queue_per_step": nm_q / max(steps, 1),
            "motor_delay_per_step": motor_d / max(steps, 1),
            "non_motor_delay_per_step": nm_d / max(steps, 1),
        }

    state, info = env.reset()
    episode_reward = 0.0
    log_reward = 0.0
    log_len = 0
    global_step = 0
    losses = []

    while global_step < total_steps:
        if stop_event.is_set():
            put("训练已由用户停止。")
            break
        mask = env.get_action_mask()
        action = agent.select_action(state, explore=True, action_mask=mask)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        agent.add(state, action, reward, next_state, done)
        loss = agent.train_step()
        if loss is not None:
            losses.append(loss)
        episode_reward += reward
        log_reward += reward
        log_len += 1
        global_step += 1
        state = next_state
        if done:
            state, _ = env.reset()
            episode_reward = 0.0
        if progress_callback:
            try:
                progress_callback(global_step, total_steps)
            except Exception:
                pass
        if global_step % log_interval == 0 and log_len > 0:
            avg_loss = sum(losses[-log_interval:]) / min(log_interval, len(losses)) if losses else 0.0
            reward_avg = log_reward / log_len
            eps = agent.epsilon()
            put(f"step {global_step} | reward_avg {reward_avg:.2f} | loss {avg_loss:.4f} | epsilon {eps:.3f}")
            try:
                log_queue.put_nowait(("plot", global_step, float(reward_avg), float(avg_loss), float(eps)))
            except Exception:
                pass
            log_reward = 0.0
            log_len = 0

        if eval_interval and eval_interval > 0 and global_step % eval_interval == 0:
            m = eval_policy(num_episodes=3, base_seed=123)
            put(
                "eval | "
                f"mean_reward {m['mean_reward']:.2f} | "
                f"motor_q {m['motor_queue_per_step']:.2f} | nm_q {m['non_motor_queue_per_step']:.2f} | "
                f"motor_d {m['motor_delay_per_step']:.2f} | nm_d {m['non_motor_delay_per_step']:.2f}"
            )
            try:
                log_queue.put_nowait(("eval", global_step, m))
            except Exception:
                pass
        if save_interval > 0 and global_step % save_interval == 0 and global_step > 0:
            path = os.path.join(checkpoint_dir, f"checkpoint_{global_step}.pt")
            # 保存时写入“实际训练使用的网络结构”，避免 checkpoint 元数据与真实网络不一致
            agent.save(path, state_dim=env.state_dim, n_actions=env.n_actions, hidden_dims=hidden_dims)
            put(f"已保存: {path}")

    if not stop_event.is_set():
        path = os.path.join(checkpoint_dir, "checkpoint_final.pt")
        agent.save(path, state_dim=env.state_dim, n_actions=env.n_actions, hidden_dims=hidden_dims)
        put(f"训练结束，最终模型: {path}")
    else:
        put("训练已中止。")
