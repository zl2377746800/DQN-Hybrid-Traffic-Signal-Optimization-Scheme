"""
训练入口：从 config 读入超参，构建环境与 DQN，运行训练循环并保存 checkpoint。
支持 config 中 resource.mode 自动限制 CPU/GPU 占用。
"""
import os
import sys

from env.config_loader import load_train_config
from env.sim_env import SimTrafficEnv
from agent.dqn import DQNAgent

try:
    from utils.resource_profile import apply_torch_threads, get_device_for_training, get_training_limits, get_current_mode_from_config
except ImportError:
    def apply_torch_threads(_=None): pass
    def get_device_for_training(_=None): return "cuda"
    def get_training_limits(mode=None, config=None): return {}
    def get_current_mode_from_config(c=None): return "auto"


def main(config_path: str = None):
    train_cfg = load_train_config(config_path)
    out_cfg = train_cfg.get("output", {})
    checkpoint_dir = out_cfg.get("checkpoint_dir", "checkpoints")
    log_interval = out_cfg.get("log_interval", 500)
    eval_interval = out_cfg.get("eval_interval", 5000)
    save_interval = out_cfg.get("save_interval", 10000)

    os.makedirs(checkpoint_dir, exist_ok=True)
    seed = train_cfg.get("training", {}).get("seed", 42)

    mode = get_current_mode_from_config(train_cfg)
    apply_torch_threads(mode)
    device = get_device_for_training(mode)
    limits = get_training_limits(mode, train_cfg)
    tc = train_cfg.get("training", {})
    nc = train_cfg.get("network", {})
    batch_size = limits.get("batch_size") or tc.get("batch_size", 64)
    buffer_size = limits.get("buffer_size") or tc.get("buffer_size", 50000)
    hidden_dims = limits.get("hidden_dims") or nc.get("hidden_dims", [128, 128])
    print(f"[资源] 档位={mode}, 设备={device}, batch={batch_size}, buffer={buffer_size}")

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

    def eval_policy(num_episodes: int = 5, base_seed: int = 123) -> dict:
        # 评估时使用新环境实例，避免训练中episode采样/状态残留影响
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

    total_steps = tc.get("total_steps", 100000)
    early_stop_patience = int(tc.get("early_stop_patience", 0) or 0)  # 以 eval 次数为单位
    best_metric = None
    no_improve_evals = 0

    # 训练指标导出（方便后续画图/分析）
    metrics_csv = os.path.join(checkpoint_dir, "train_metrics.csv")
    try:
        with open(metrics_csv, "w", encoding="utf-8") as f:
            f.write("step,reward_avg,loss,epsilon\n")
    except Exception:
        metrics_csv = None
    state, info = env.reset()
    episode_reward = 0.0
    episode_len = 0
    global_step = 0
    log_reward = 0.0
    log_len = 0
    losses = []

    while global_step < total_steps:
        mask = env.get_action_mask()
        action = agent.select_action(state, explore=True, action_mask=mask)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        agent.add(state, action, reward, next_state, done)
        loss = agent.train_step()
        if loss is not None:
            losses.append(loss)

        episode_reward += reward
        episode_len += 1
        log_reward += reward
        log_len += 1
        global_step += 1
        state = next_state

        if done:
            state, _ = env.reset()
            episode_reward = 0.0
            episode_len = 0

        if global_step % log_interval == 0 and log_len > 0:
            avg_loss = sum(losses[-log_interval:]) / min(log_interval, len(losses)) if losses else 0.0
            reward_avg = log_reward / log_len
            eps = agent.epsilon()
            print(
                f"step {global_step} | reward_avg {reward_avg:.2f} | "
                f"loss {avg_loss:.4f} | epsilon {eps:.3f}"
            )
            # 追加到 CSV
            if metrics_csv is not None:
                try:
                    with open(metrics_csv, "a", encoding="utf-8") as f:
                        f.write(f"{global_step},{reward_avg:.6f},{avg_loss:.6f},{eps:.6f}\n")
                except Exception:
                    pass
            log_reward = 0.0
            log_len = 0

        if eval_interval and eval_interval > 0 and global_step % eval_interval == 0:
            m = eval_policy(num_episodes=5, base_seed=123)
            mean_r = m["mean_reward"]
            print(
                "eval | "
                f"mean_reward {mean_r:.2f} | "
                f"motor_q {m['motor_queue_per_step']:.2f} | nm_q {m['non_motor_queue_per_step']:.2f} | "
                f"motor_d {m['motor_delay_per_step']:.2f} | nm_d {m['non_motor_delay_per_step']:.2f}"
            )
            # 保存 best checkpoint（按 mean_reward 最大）
            is_best = best_metric is None or mean_r > best_metric
            if is_best:
                best_metric = mean_r
                no_improve_evals = 0
                best_path = os.path.join(checkpoint_dir, "checkpoint_best.pt")
                agent.save(best_path, state_dim=env.state_dim, n_actions=env.n_actions, hidden_dims=hidden_dims)
                print(f"New best checkpoint saved to {best_path} (mean_reward={mean_r:.2f})")
            else:
                no_improve_evals += 1
                if early_stop_patience > 0 and no_improve_evals >= early_stop_patience:
                    print(f"Early stopping triggered after {no_improve_evals} evals without improvement.")
                    break

        if save_interval > 0 and global_step % save_interval == 0 and global_step > 0:
            path = os.path.join(checkpoint_dir, f"checkpoint_{global_step}.pt")
            agent.save(path, state_dim=env.state_dim, n_actions=env.n_actions, hidden_dims=hidden_dims)
            print(f"Saved checkpoint to {path}")

    path = os.path.join(checkpoint_dir, "checkpoint_final.pt")
    agent.save(path, state_dim=env.state_dim, n_actions=env.n_actions, hidden_dims=hidden_dims)
    print(f"Training done. Final checkpoint: {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
