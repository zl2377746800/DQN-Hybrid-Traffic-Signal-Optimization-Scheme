"""
评估脚本：加载 checkpoint 与配置，运行若干 episode，输出平均延误与排队等指标。
"""
import argparse
import os
import sys

from env.config_loader import load_train_config
from env.sim_env import SimTrafficEnv
from agent.dqn import DQNAgent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=str, help="Checkpoint 路径，如 checkpoints/checkpoint_final.pt")
    parser.add_argument("-n", "--num_episodes", type=int, default=10, help="评估 episode 数")
    parser.add_argument("--config", type=str, default=None, help="训练配置路径，默认 config/train.yaml")
    parser.add_argument("--seed", type=int, default=123, help="评估用随机种子")
    args = parser.parse_args()

    train_cfg = load_train_config(args.config)
    env = SimTrafficEnv(
        intersection_name=train_cfg.get("intersection", "intersection/cross_4arm.yaml"),
        train_config=train_cfg,
        arrival_rate_per_lane_group=train_cfg.get("arrival_rate_per_lane_group", 0.15),
        step_seconds=train_cfg.get("step_seconds", 5),
        seed=args.seed,
    )
    agent = DQNAgent(
        state_dim=env.state_dim,
        n_actions=env.n_actions,
        hidden_dims=train_cfg.get("network", {}).get("hidden_dims", [128, 128]),
        learning_rate=0.0005,
        gamma=0.99,
        buffer_size=1000,
        batch_size=32,
        seed=args.seed,
    )
    agent.load(args.checkpoint)

    total_reward_sum = 0.0
    motor_queue_sum = 0.0
    non_motor_queue_sum = 0.0
    motor_delay_sum = 0.0
    non_motor_delay_sum = 0.0
    step_count = 0

    for ep in range(args.num_episodes):
        state, info = env.reset(seed=args.seed + ep)
        ep_reward = 0.0
        ep_motor_q = 0.0
        ep_nm_q = 0.0
        ep_motor_d = 0.0
        ep_nm_d = 0.0
        ep_steps = 0
        while True:
            mask = env.get_action_mask()
            action = agent.select_action(state, explore=False, action_mask=mask)
            next_state, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_motor_q += info.get("motor_queue", 0.0)
            ep_nm_q += info.get("non_motor_queue", 0.0)
            ep_motor_d += info.get("motor_delay", 0.0)
            ep_nm_d += info.get("non_motor_delay", 0.0)
            ep_steps += 1
            state = next_state
            if terminated or truncated:
                break
        total_reward_sum += ep_reward
        motor_queue_sum += ep_motor_q
        non_motor_queue_sum += ep_nm_q
        motor_delay_sum += ep_motor_d
        non_motor_delay_sum += ep_nm_d
        step_count += ep_steps

    n = args.num_episodes
    steps = step_count
    print("Evaluation results (no exploration):")
    print(f"  Episodes: {n}")
    print(f"  Total steps: {steps}")
    print(f"  Mean episode reward: {total_reward_sum / n:.2f}")
    print(f"  Mean motor queue (per step): {motor_queue_sum / max(steps, 1):.2f}")
    print(f"  Mean non-motor queue (per step): {non_motor_queue_sum / max(steps, 1):.2f}")
    print(f"  Mean motor delay (per step): {motor_delay_sum / max(steps, 1):.2f}")
    print(f"  Mean non-motor delay (per step): {non_motor_delay_sum / max(steps, 1):.2f}")


if __name__ == "__main__":
    main()
