"""
DQN 智能体：MLP Q 网络、Target 网络、ε-greedy、TD 更新。
"""
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent.replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden_dims: List[int] = (128, 128)):
        super().__init__()
        dims = [state_dim] + list(hidden_dims) + [n_actions]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        hidden_dims: Optional[List[int]] = None,
        learning_rate: float = 0.0005,
        gamma: float = 0.99,
        buffer_size: int = 50000,
        batch_size: int = 64,
        target_update_freq: int = 100,
        double_dqn: bool = True,
        grad_clip_norm: float = 10.0,
        tau: Optional[float] = None,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 20000,
        seed: Optional[int] = None,
        device: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.double_dqn = bool(double_dqn)
        self.grad_clip_norm = float(grad_clip_norm) if grad_clip_norm is not None else 0.0
        self.tau = float(tau) if tau is not None else None
        self.epsilon_decay_steps = epsilon_decay_steps
        self.epsilon_end = epsilon_end
        self.epsilon_start = epsilon_start
        self._step_count = 0
        self._rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)

        hidden_dims = hidden_dims or [128, 128]
        self.q_net = QNetwork(state_dim, n_actions, hidden_dims).to(self.device)
        self.target_net = QNetwork(state_dim, n_actions, hidden_dims).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=learning_rate)
        self.replay = ReplayBuffer(buffer_size, state_dim, seed=seed)

    def epsilon(self) -> float:
        if self._step_count >= self.epsilon_decay_steps:
            return self.epsilon_end
        t = self._step_count / self.epsilon_decay_steps
        return self.epsilon_start + t * (self.epsilon_end - self.epsilon_start)

    def select_action(self, state: np.ndarray, explore: bool = True, action_mask: Optional[np.ndarray] = None) -> int:
        if explore and self._rng.random() < self.epsilon():
            if action_mask is not None:
                valid = np.where(action_mask > 0.5)[0]
                if len(valid) == 0:
                    return 0
                return int(self._rng.choice(valid))
            return int(self._rng.integers(0, self.n_actions))
        with torch.no_grad():
            x = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
            q = self.q_net(x).squeeze(0).cpu().numpy()
            if action_mask is not None:
                q = np.where(action_mask > 0.5, q, -1e9)
            return int(np.argmax(q))

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        self.replay.add(state, action, reward, next_state, done)

    def train_step(self) -> Optional[float]:
        if len(self.replay) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)
        states = torch.from_numpy(states).to(self.device)
        actions = torch.from_numpy(actions).long().to(self.device)
        rewards = torch.from_numpy(rewards).to(self.device)
        next_states = torch.from_numpy(next_states).to(self.device)
        dones = torch.from_numpy(dones).to(self.device)

        q = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.q_net(next_states).argmax(1)
                next_q = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            else:
                next_q = self.target_net(next_states).max(1)[0]
            target = rewards + self.gamma * next_q * (1 - dones)
        loss = F.smooth_l1_loss(q, target)  # Huber loss 更稳健
        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip_norm and self.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.grad_clip_norm)
        self.optimizer.step()
        self._step_count += 1
        if self.tau is not None and 0.0 < self.tau < 1.0:
            # 软更新：target = (1-tau)*target + tau*online
            with torch.no_grad():
                for p_t, p in zip(self.target_net.parameters(), self.q_net.parameters()):
                    p_t.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)
        else:
            if self._step_count % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())
        return loss.item()

    def save(self, path: str, state_dim: Optional[int] = None, n_actions: Optional[int] = None, hidden_dims: Optional[List[int]] = None) -> None:
        state_dim = state_dim or self.replay.state_dim
        n_actions = n_actions or self.n_actions
        if hidden_dims is None:
            # 从当前网络推断
            layers = [m for m in self.q_net.net if isinstance(m, nn.Linear)]
            hidden_dims = [layers[i].out_features for i in range(1, len(layers))]
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step_count": self._step_count,
                "state_dim": state_dim,
                "n_actions": n_actions,
                "hidden_dims": hidden_dims,
            },
            path,
        )

    def load(self, path: str, state_dim: Optional[int] = None, n_actions: Optional[int] = None, hidden_dims: Optional[List[int]] = None) -> None:
        data = torch.load(path, map_location=self.device, weights_only=False)
        
        # 始终从state_dict推断架构（最可靠），忽略checkpoint中可能错误的架构信息
        q_net_state = data["q_net"]
        if "net.0.weight" not in q_net_state:
            raise ValueError(f"无法从checkpoint推断架构：checkpoint格式不正确")
        
        # 从权重形状推断架构（这是最可靠的方法）
        # QNetwork结构：net.0 (Linear), net.1 (ReLU), net.2 (Linear), net.3 (ReLU), net.4 (Linear)
        # net.0.weight: [hidden1, state_dim]
        # net.2.weight: [hidden2, hidden1] 或 [n_actions, hidden1]（如果只有一层hidden）
        # net.4.weight: [n_actions, hidden2]（如果有两层hidden）
        first_layer = q_net_state["net.0.weight"]
        inferred_state_dim = int(first_layer.shape[1])  # 输入维度
        hidden_dims_list = [int(first_layer.shape[0])]  # 第一个hidden层
        
        # 检查是否有第二层hidden层
        inferred_n_actions = None
        if "net.2.weight" in q_net_state:
            second_layer = q_net_state["net.2.weight"]
            if "net.4.weight" in q_net_state:
                # 有第二层hidden层：net.0 -> hidden1, net.2 -> hidden2, net.4 -> n_actions
                hidden_dims_list.append(int(second_layer.shape[0]))
                inferred_n_actions = int(q_net_state["net.4.weight"].shape[0])
            else:
                # net.2就是输出层（只有一层hidden）：net.0 -> hidden1, net.2 -> n_actions
                inferred_n_actions = int(second_layer.shape[0])
        else:
            # 只有一层（net.0是输出层，这种情况不应该发生，但处理一下）
            inferred_n_actions = int(first_layer.shape[0])
        
        # 使用推断出的架构（忽略传入的参数和checkpoint中可能错误的架构信息）
        state_dim = inferred_state_dim
        n_actions = inferred_n_actions
        hidden_dims = hidden_dims_list
        
        # 验证推断出的架构
        if hidden_dims is None or len(hidden_dims) == 0:
            raise ValueError("无法推断hidden_dims，checkpoint格式可能不正确")
        
        # 重新创建网络以匹配checkpoint的架构
        self.q_net = QNetwork(state_dim, n_actions, hidden_dims).to(self.device)
        self.target_net = QNetwork(state_dim, n_actions, hidden_dims).to(self.device)
        self.n_actions = n_actions
        
        # 验证架构是否匹配
        checkpoint_state = data["q_net"]
        current_state = self.q_net.state_dict()
        mismatches = []
        for key in checkpoint_state.keys():
            if key not in current_state:
                mismatches.append(f"{key}: checkpoint中存在但当前模型中不存在")
            elif checkpoint_state[key].shape != current_state[key].shape:
                mismatches.append(f"{key}: checkpoint {checkpoint_state[key].shape} vs 当前 {current_state[key].shape}")
        
        if mismatches:
            # 架构不匹配，给出详细错误信息
            raise RuntimeError(
                f"无法加载checkpoint：架构不匹配。\n"
                f"推断的架构: state_dim={state_dim}, n_actions={n_actions}, hidden_dims={hidden_dims}\n"
                f"不匹配的层:\n" + "\n".join(mismatches) + f"\n"
                f"请确保checkpoint与当前代码版本兼容，或使用匹配的配置重新训练。"
            )
        
        # 架构匹配，正常加载
        self.q_net.load_state_dict(data["q_net"])
        
        # 加载target_net
        try:
            missing_keys, unexpected_keys = self.target_net.load_state_dict(data["target_net"], strict=False)
            if missing_keys:
                # 如果target_net加载失败，从q_net复制
                self.target_net.load_state_dict(self.q_net.state_dict())
        except Exception:
            # 如果target_net加载失败，从q_net复制
            self.target_net.load_state_dict(self.q_net.state_dict())
        if "optimizer" in data:
            # 重新创建optimizer以匹配新网络
            # 尝试从checkpoint的optimizer状态中获取learning_rate
            lr = 0.0005  # 默认值
            if hasattr(self, 'optimizer') and self.optimizer.param_groups:
                lr = self.optimizer.param_groups[0]['lr']
            elif "optimizer" in data:
                try:
                    # 尝试从保存的optimizer状态中读取lr
                    opt_state = data["optimizer"]
                    if "param_groups" in opt_state and len(opt_state["param_groups"]) > 0:
                        lr = opt_state["param_groups"][0].get("lr", lr)
                except Exception:
                    pass
            self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
            try:
                self.optimizer.load_state_dict(data["optimizer"])
            except Exception:
                # 如果optimizer状态不匹配（例如架构改变），使用新的optimizer
                # 这对于评估场景没问题，因为不会继续训练
                pass
        if "step_count" in data:
            self._step_count = data["step_count"]
