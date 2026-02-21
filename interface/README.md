# 真实信号机/数据源对接指南

本文档详细说明如何将本系统的 DQN 智能体与**真实路口信号机**或**检测器数据源**对接，替换仿真环境，实现真实场景下的动态信号灯优化。

---

## 📋 目录

- [对接概述](#对接概述)
- [接口规范](#接口规范)
- [状态向量对齐](#状态向量对齐)
- [动作下发机制](#动作下发机制)
- [实现步骤](#实现步骤)
- [示例代码](#示例代码)
- [常见问题](#常见问题)
- [测试与验证](#测试与验证)

---

## 🎯 对接概述

### 核心思想

本系统的 DQN 智能体仅依赖 `env/base.py` 中定义的 **`TrafficSignalEnvBase`** 抽象接口。只要真实环境实现了与该接口**语义一致**的方法，就可以：

1. ✅ **直接加载**已训练的 checkpoint，无需重新训练
2. ✅ **复用**训练好的 DQN 网络
3. ✅ **统一**训练、评估、真实部署的代码路径

### 对接架构

```
真实信号机/检测器
    ↓
[您的适配器类] (继承 TrafficSignalEnvBase)
    ↓
DQNAgent.select_action() → 相位建议
    ↓
[您的适配器类].step(action) → 下发到信号机
```

### 对接流程

1. **数据采集**：从检测器/信号机读取当前交通状态
2. **状态构建**：将真实数据转换为与仿真一致的状态向量
3. **DQN 推理**：调用 `agent.select_action(state)` 获取相位建议
4. **动作下发**：将相位建议映射为信号机协议并发送
5. **状态更新**：等待一步后读取下一状态，循环

---

## 📐 接口规范

### 抽象基类：`TrafficSignalEnvBase`

位置：`env/base.py`

```python
from env.base import TrafficSignalEnvBase
import numpy as np
from typing import Dict, Optional, Tuple, Any

class TrafficSignalEnvBase(ABC):
    @property
    @abstractmethod
    def state_dim(self) -> int:
        """状态向量维度，必须与仿真环境一致"""
        pass

    @property
    @abstractmethod
    def n_actions(self) -> int:
        """离散动作数量（相位数量），与路口相位配置一致"""
        pass

    @abstractmethod
    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """重置环境，返回初始状态和info字典"""
        pass

    @abstractmethod
    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """执行一步，返回下一状态、奖励、终止标志、截断标志、info字典"""
        pass

    def get_action_mask(self) -> Optional[np.ndarray]:
        """返回动作掩码，形状 (n_actions,)，1表示合法，0表示非法"""
        return None  # 默认全部合法
```

### 必须实现的属性

#### 1. `state_dim` (int)

**说明**：状态向量维度，必须与仿真环境**完全一致**。

**计算方式**：
```python
state_dim = n_lane_groups * 2 + n_phases + 1
```

**示例**（十字路口，12个车道组，4个相位）：
- `state_dim = 12 * 2 + 4 + 1 = 29`

**获取方式**：
- 从路口配置文件中读取 `lane_groups` 和 `phases` 数量
- 或直接使用仿真环境的 `env.state_dim`

#### 2. `n_actions` (int)

**说明**：离散动作数量（相位数量），与路口相位配置一致。

**获取方式**：
- 从路口配置文件中读取 `phases` 列表长度
- 或直接使用仿真环境的 `env.n_actions`

### 必须实现的方法

#### 1. `reset(seed=None, options=None) -> (state, info)`

**功能**：重置环境，返回初始状态。

**参数**：
- `seed` (Optional[int])：随机种子（真实环境可能不需要）
- `options` (Optional[Dict])：额外选项（如初始相位）

**返回**：
- `state` (np.ndarray)：形状 `(state_dim,)`，dtype `float32`
- `info` (Dict)：额外信息（如当前相位、时间等）

**实现要点**：
1. 从检测器/信号机读取初始状态
2. 构建状态向量（见[状态向量对齐](#状态向量对齐)）
3. 返回 `(state, info)`

**示例**：
```python
def reset(self, *, seed=None, options=None):
    # 从信号机读取初始状态
    current_phase = self.signal_controller.get_current_phase()
    queues = self.detector.get_queue_lengths()  # 各车道组排队
    delays = self.detector.get_average_delays()  # 各车道组延误
    
    # 构建状态向量
    state = self._build_state(queues, delays, current_phase, elapsed_time=0.0)
    
    info = {
        "current_phase": current_phase,
        "step": 0,
    }
    return state.astype(np.float32), info
```

#### 2. `step(action) -> (next_state, reward, terminated, truncated, info)`

**功能**：执行一步，下发相位动作，返回下一状态和奖励。

**参数**：
- `action` (int)：相位索引，范围 `[0, n_actions-1]`

**返回**：
- `next_state` (np.ndarray)：形状 `(state_dim,)`，dtype `float32`
- `reward` (float)：奖励值（通常为负值）
- `terminated` (bool)：是否终止（真实环境通常为 False）
- `truncated` (bool)：是否截断（真实环境通常为 False）
- `info` (Dict)：额外信息（排队、延误等）

**实现要点**：
1. **下发动作**：将 `action` 映射为信号机协议中的相位编号并发送
2. **等待执行**：等待一个时间步（如 5 秒）
3. **读取状态**：从检测器读取新的排队、延误、相位
4. **计算奖励**：根据延误、排队计算奖励（见[奖励计算](#奖励计算)）
5. **构建状态**：构建下一状态向量

**示例**：
```python
def step(self, action: int):
    # 1. 下发相位到信号机
    phase_id = self._action_to_phase_id(action)
    self.signal_controller.set_phase(phase_id)
    
    # 2. 等待一个时间步（5秒）
    time.sleep(self.step_seconds)
    
    # 3. 读取新状态
    current_phase = self.signal_controller.get_current_phase()
    queues = self.detector.get_queue_lengths()
    delays = self.detector.get_average_delays()
    elapsed = self.signal_controller.get_phase_elapsed_time()
    
    # 4. 构建状态向量
    next_state = self._build_state(queues, delays, current_phase, elapsed)
    
    # 5. 计算奖励
    reward = self._compute_reward(queues, delays, action, self._prev_action)
    self._prev_action = action
    
    # 6. 返回结果
    info = {
        "current_phase": current_phase,
        "motor_queue": sum(q for i, q in enumerate(queues) if self.lane_group_types[i] == "motor"),
        "non_motor_queue": sum(q for i, q in enumerate(queues) if self.lane_group_types[i] == "non_motor"),
        "motor_delay": sum(d for i, d in enumerate(delays) if self.lane_group_types[i] == "motor"),
        "non_motor_delay": sum(d for i, d in enumerate(delays) if self.lane_group_types[i] == "non_motor"),
    }
    return next_state.astype(np.float32), reward, False, False, info
```

### 可选方法

#### `get_action_mask() -> Optional[np.ndarray]`

**功能**：返回动作掩码，用于约束动作空间。

**返回**：
- `None`：表示全部动作合法
- `np.ndarray`：形状 `(n_actions,)`，1 表示合法，0 表示非法

**使用场景**：
- **最小绿灯约束**：当前相位未达到最小绿灯时间时，禁止切换到其他相位
- **相位冲突**：某些相位组合不允许连续切换

**示例**：
```python
def get_action_mask(self):
    current_phase = self.signal_controller.get_current_phase()
    elapsed = self.signal_controller.get_phase_elapsed_time()
    min_green = self.phase_min_greens[current_phase]
    
    mask = np.ones(self.n_actions, dtype=np.float32)
    if elapsed < min_green:
        # 最小绿灯未满，禁止切换到其他相位
        mask[:] = 0.0
        mask[current_phase] = 1.0
    
    return mask
```

---

## 🔢 状态向量对齐

### 状态向量结构

状态向量维度 = `n_lane_groups * 2 + n_phases + 1`

**组成**：
1. **排队长度**（`n_lane_groups` 维）：各车道组当前排队长度（归一化）
2. **平均延误**（`n_lane_groups` 维）：各车道组平均延误（归一化）
3. **相位 one-hot**（`n_phases` 维）：当前相位 one-hot 编码
4. **相位持续时间**（1 维）：当前相位已持续时间（归一化）

### 车道组顺序

**重要**：状态向量中车道组的顺序必须与**路口配置文件**（如 `config/intersection/cross_4arm.yaml`）中的 `lane_groups` 列表顺序**完全一致**。

**示例**（十字路口）：
```yaml
lane_groups:
  - id: N_through_motor    # 索引 0
  - id: N_left_motor       # 索引 1
  - id: N_through_nm       # 索引 2
  - id: S_through_motor    # 索引 3
  - id: S_left_motor      # 索引 4
  - id: S_through_nm      # 索引 5
  - id: E_through_motor   # 索引 6
  - id: E_left_motor      # 索引 7
  - id: E_through_nm      # 索引 8
  - id: W_through_motor   # 索引 9
  - id: W_left_motor      # 索引 10
  - id: W_through_nm     # 索引 11
```

状态向量顺序：
```
[0:12]  = [N_through_motor排队, N_left_motor排队, ..., W_through_nm排队]
[12:24] = [N_through_motor延误, N_left_motor延误, ..., W_through_nm延误]
[24:28] = [相位0 one-hot, 相位1 one-hot, 相位2 one-hot, 相位3 one-hot]
[28]    = 相位持续时间（归一化）
```

### 归一化方法

#### 1. 排队长度归一化

```python
normalize_queue = 50.0  # 归一化因子（可从配置读取）
queue_normalized = queue / max(normalize_queue, 1e-6)
```

**说明**：
- 假设最大排队长度为 50 辆车
- 真实环境可根据历史数据调整 `normalize_queue`

#### 2. 延误归一化

```python
normalize_delay = 60.0  # 归一化因子（秒）
delay_normalized = np.clip(delay / max(normalize_delay, 1e-6), 0, 1)
```

**说明**：
- 假设最大延误为 60 秒
- 使用 `clip` 限制在 [0, 1] 范围

#### 3. 相位持续时间归一化

```python
max_phase_time = 120.0  # 最大相位持续时间（秒）
elapsed_normalized = min(elapsed_time / max_phase_time, 1.0)
```

**说明**：
- 假设单个相位最长持续 120 秒
- 超过最大值时归一化为 1.0

### 状态构建示例

```python
def _build_state(self, queues, delays, current_phase, elapsed_time):
    """
    构建状态向量
    
    Args:
        queues: List[float]，各车道组排队长度（顺序与配置一致）
        delays: List[float]，各车道组平均延误（顺序与配置一致）
        current_phase: int，当前相位索引 [0, n_phases-1]
        elapsed_time: float，当前相位已持续时间（秒）
    """
    n_lg = len(queues)
    n_phases = self.n_actions
    
    # 1. 排队长度（归一化）
    queues_norm = np.array(queues, dtype=np.float32) / max(self.normalize_queue, 1e-6)
    
    # 2. 延误（归一化并裁剪）
    delays_norm = np.clip(
        np.array(delays, dtype=np.float32) / max(self.normalize_delay, 1e-6),
        0, 1
    )
    
    # 3. 相位 one-hot
    phase_onehot = np.zeros(n_phases, dtype=np.float32)
    if 0 <= current_phase < n_phases:
        phase_onehot[current_phase] = 1.0
    
    # 4. 相位持续时间（归一化）
    elapsed_norm = np.array([min(elapsed_time / self.max_phase_time, 1.0)], dtype=np.float32)
    
    # 5. 拼接
    state = np.concatenate([queues_norm, delays_norm, phase_onehot, elapsed_norm])
    return state
```

---

## 🎮 动作下发机制

### 动作到相位映射

**动作索引** `action` 直接对应路口配置文件中 `phases` 列表的下标。

**示例**（十字路口）：
```yaml
phases:
  - id: 0
    name: 东西直行
  - id: 1
    name: 东西左转
  - id: 2
    name: 南北直行
  - id: 3
    name: 南北左转
```

- `action=0` → 相位 0（东西直行）
- `action=1` → 相位 1（东西左转）
- `action=2` → 相位 2（南北直行）
- `action=3` → 相位 3（南北左转）

### 信号机协议映射

不同信号机厂商的协议不同，需要将相位索引映射为协议中的相位编号。

**示例**：
```python
def _action_to_phase_id(self, action: int) -> int:
    """
    将动作索引映射为信号机协议中的相位编号
    
    注意：不同信号机厂商的相位编号可能不同
    """
    # 方式1：直接映射（动作索引 = 相位编号）
    return action
    
    # 方式2：查表映射（如果信号机相位编号不是从0开始）
    phase_mapping = {
        0: 1,  # DQN动作0 → 信号机相位1
        1: 2,  # DQN动作1 → 信号机相位2
        2: 3,  # DQN动作2 → 信号机相位3
        3: 4,  # DQN动作3 → 信号机相位4
    }
    return phase_mapping.get(action, action)
```

### 相位切换约束

#### 1. 最小绿灯时间

在 `step()` 中检查当前相位是否达到最小绿灯时间，未达到时**忽略动作**或**延迟切换**。

```python
def step(self, action: int):
    current_phase = self.signal_controller.get_current_phase()
    elapsed = self.signal_controller.get_phase_elapsed_time()
    min_green = self.phase_min_greens[current_phase]
    
    # 最小绿灯未满，保持当前相位
    if elapsed < min_green and action != current_phase:
        action = current_phase
    
    # 下发相位
    self.signal_controller.set_phase(action)
    # ...
```

#### 2. 黄灯时间

切换相位前，先设置黄灯，等待黄灯时间后再切换到新相位。

```python
def step(self, action: int):
    current_phase = self.signal_controller.get_current_phase()
    
    if action != current_phase:
        # 1. 设置黄灯
        self.signal_controller.set_yellow(current_phase)
        time.sleep(self.yellow_time)
        
        # 2. 切换到新相位
        self.signal_controller.set_phase(action)
    else:
        # 保持当前相位
        self.signal_controller.set_phase(action)
    
    # 等待一个时间步
    time.sleep(self.step_seconds)
    # ...
```

---

## 🛠️ 实现步骤

### 步骤 1：确定数据源

**需要获取的数据**：
1. **各车道组排队长度**：从检测器（如地磁、视频）读取
2. **各车道组平均延误**：从检测器或历史数据计算
3. **当前相位**：从信号机读取
4. **相位持续时间**：从信号机读取或自行计时

**数据源类型**：
- **检测器**：地磁线圈、视频检测器、雷达等
- **信号机**：SCATS、SCOOT、本地信号机等
- **数据接口**：REST API、数据库、MQTT、TCP/IP 等

### 步骤 2：实现适配器类

创建新文件 `env/real_adapter.py`：

```python
from env.base import TrafficSignalEnvBase
import numpy as np
from typing import Dict, Optional, Any, Tuple
import time

class RealTrafficEnv(TrafficSignalEnvBase):
    def __init__(self, intersection_config_path: str, ...):
        # 1. 加载路口配置
        from env.config_loader import load_intersection_config
        self.config = load_intersection_config(intersection_config_path)
        
        # 2. 初始化数据源连接
        self.signal_controller = YourSignalController(...)
        self.detector = YourDetector(...)
        
        # 3. 设置参数
        self.n_lane_groups = len(self.config["lane_groups"])
        self.n_phases = len(self.config["phases"])
        self.state_dim = self.n_lane_groups * 2 + self.n_phases + 1
        self.n_actions = self.n_phases
        
        self.normalize_queue = 50.0
        self.normalize_delay = 60.0
        self.max_phase_time = 120.0
        self.step_seconds = 5
        
        self.phase_min_greens = [p.get("min_green", 5) for p in self.config["phases"]]
        self.yellow_time = self.config.get("yellow_time", 3)
        
        self._prev_action = None
    
    @property
    def state_dim(self) -> int:
        return self.state_dim
    
    @property
    def n_actions(self) -> int:
        return self.n_actions
    
    def reset(self, *, seed=None, options=None):
        # 实现重置逻辑
        pass
    
    def step(self, action: int):
        # 实现步进逻辑
        pass
    
    def get_action_mask(self):
        # 实现动作掩码（可选）
        pass
```

### 步骤 3：状态对齐

确保状态向量的：
- ✅ **维度**：与仿真环境一致
- ✅ **顺序**：车道组顺序与配置一致
- ✅ **归一化**：使用相同的归一化因子
- ✅ **数据类型**：`dtype=np.float32`

### 步骤 4：动作下发

实现 `step()` 中的动作下发逻辑：
1. 检查最小绿灯约束
2. 设置黄灯（如需要）
3. 下发相位到信号机
4. 等待一个时间步
5. 读取新状态

### 步骤 5：奖励计算（可选）

如果需要在真实环境中计算奖励（用于在线学习或评估），实现与仿真一致的奖励函数：

```python
def _compute_reward(self, queues, delays, action, prev_action):
    """
    计算奖励（与仿真环境一致）
    """
    # 机动车延误
    motor_delay = sum(d for i, d in enumerate(delays) 
                      if self.lane_group_types[i] == "motor")
    # 非机动车延误
    non_motor_delay = sum(d for i, d in enumerate(delays) 
                          if self.lane_group_types[i] == "non_motor")
    # 机动车排队
    motor_queue = sum(q for i, q in enumerate(queues) 
                      if self.lane_group_types[i] == "motor")
    # 非机动车排队
    non_motor_queue = sum(q for i, q in enumerate(queues) 
                           if self.lane_group_types[i] == "non_motor")
    
    # 奖励权重（从配置读取）
    reward = (
        -self.weight_delay_motor * motor_delay
        - self.weight_delay_non_motor * non_motor_delay
        - self.weight_queue_motor * motor_queue
        - self.weight_queue_non_motor * non_motor_queue
    )
    
    # 相位切换惩罚
    if prev_action is not None and action != prev_action:
        reward -= self.phase_switch_penalty
    
    return reward
```

### 步骤 6：集成到系统

在 `run_gui.py` 或自定义脚本中使用：

```python
from env.real_adapter import RealTrafficEnv
from agent.dqn import DQNAgent

# 1. 创建真实环境
env = RealTrafficEnv(
    intersection_config_path="config/intersection/cross_4arm.yaml",
    signal_controller_api="http://localhost:8080",
    detector_api="http://localhost:8081",
)

# 2. 加载 DQN 智能体
agent = DQNAgent(
    state_dim=env.state_dim,
    n_actions=env.n_actions,
    hidden_dims=[128, 128],
)
agent.load("checkpoints/checkpoint_final.pt")

# 3. 运行循环
state, info = env.reset()
while True:
    mask = env.get_action_mask()
    action = agent.select_action(state, explore=False, action_mask=mask)
    next_state, reward, terminated, truncated, info = env.step(action)
    
    print(f"Phase: {info['current_phase']}, Reward: {reward:.2f}")
    
    state = next_state
    if terminated or truncated:
        break
```

---

## 💻 示例代码

### 完整示例：REST API 对接

假设信号机和检测器都提供 REST API：

```python
import requests
import numpy as np
import time
from env.base import TrafficSignalEnvBase
from env.config_loader import load_intersection_config
from typing import Dict, Optional, Tuple, Any

class RESTTrafficEnv(TrafficSignalEnvBase):
    def __init__(
        self,
        intersection_config_path: str,
        signal_api_base: str,
        detector_api_base: str,
        step_seconds: int = 5,
    ):
        self.config = load_intersection_config(intersection_config_path)
        self.signal_api = signal_api_base
        self.detector_api = detector_api_base
        self.step_seconds = step_seconds
        
        self.n_lane_groups = len(self.config["lane_groups"])
        self.n_phases = len(self.config["phases"])
        self._state_dim = self.n_lane_groups * 2 + self.n_phases + 1
        self._n_actions = self.n_phases
        
        self.normalize_queue = 50.0
        self.normalize_delay = 60.0
        self.max_phase_time = 120.0
        
        self.phase_min_greens = [
            p.get("min_green", self.config.get("min_green_time", 5))
            for p in self.config["phases"]
        ]
        self.yellow_time = self.config.get("yellow_time", 3)
        
        self._prev_action = None
        self._lane_group_ids = [lg["id"] for lg in self.config["lane_groups"]]
        self._lane_group_types = [
            lg.get("vehicle_type", "motor") for lg in self.config["lane_groups"]
        ]
    
    @property
    def state_dim(self) -> int:
        return self._state_dim
    
    @property
    def n_actions(self) -> int:
        return self._n_actions
    
    def _get_signal_status(self) -> Dict:
        """从信号机 API 获取当前状态"""
        response = requests.get(f"{self.signal_api}/status")
        return response.json()
    
    def _get_detector_data(self) -> Dict:
        """从检测器 API 获取排队和延误"""
        response = requests.get(f"{self.detector_api}/data")
        return response.json()
    
    def _set_phase(self, phase_id: int):
        """下发相位到信号机"""
        requests.post(f"{self.signal_api}/set_phase", json={"phase": phase_id})
    
    def _build_state(
        self, queues: list, delays: list, current_phase: int, elapsed: float
    ) -> np.ndarray:
        """构建状态向量"""
        queues_norm = np.array(queues, dtype=np.float32) / max(
            self.normalize_queue, 1e-6
        )
        delays_norm = np.clip(
            np.array(delays, dtype=np.float32) / max(self.normalize_delay, 1e-6), 0, 1
        )
        phase_onehot = np.zeros(self.n_phases, dtype=np.float32)
        if 0 <= current_phase < self.n_phases:
            phase_onehot[current_phase] = 1.0
        elapsed_norm = np.array(
            [min(elapsed / self.max_phase_time, 1.0)], dtype=np.float32
        )
        return np.concatenate([queues_norm, delays_norm, phase_onehot, elapsed_norm])
    
    def reset(self, *, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        """重置环境"""
        signal_status = self._get_signal_status()
        detector_data = self._get_detector_data()
        
        current_phase = signal_status["current_phase"]
        queues = [
            detector_data["queues"].get(lg_id, 0.0) for lg_id in self._lane_group_ids
        ]
        delays = [
            detector_data["delays"].get(lg_id, 0.0) for lg_id in self._lane_group_ids
        ]
        elapsed = signal_status.get("phase_elapsed", 0.0)
        
        state = self._build_state(queues, delays, current_phase, elapsed)
        info = {"current_phase": current_phase, "step": 0}
        self._prev_action = None
        return state, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """执行一步"""
        signal_status = self._get_signal_status()
        current_phase = signal_status["current_phase"]
        elapsed = signal_status.get("phase_elapsed", 0.0)
        
        # 检查最小绿灯约束
        if elapsed < self.phase_min_greens[current_phase] and action != current_phase:
            action = current_phase
        
        # 切换相位
        if action != current_phase:
            # 设置黄灯
            requests.post(f"{self.signal_api}/set_yellow", json={"phase": current_phase})
            time.sleep(self.yellow_time)
        
        # 下发新相位
        self._set_phase(action)
        
        # 等待一个时间步
        time.sleep(self.step_seconds)
        
        # 读取新状态
        signal_status = self._get_signal_status()
        detector_data = self._get_detector_data()
        
        current_phase = signal_status["current_phase"]
        queues = [
            detector_data["queues"].get(lg_id, 0.0) for lg_id in self._lane_group_ids
        ]
        delays = [
            detector_data["delays"].get(lg_id, 0.0) for lg_id in self._lane_group_ids
        ]
        elapsed = signal_status.get("phase_elapsed", 0.0)
        
        next_state = self._build_state(queues, delays, current_phase, elapsed)
        
        # 计算奖励（可选）
        reward = -sum(queues) - sum(delays)  # 简化版
        if self._prev_action is not None and action != self._prev_action:
            reward -= 0.1
        
        info = {
            "current_phase": current_phase,
            "motor_queue": sum(
                q
                for i, q in enumerate(queues)
                if self._lane_group_types[i] == "motor"
            ),
            "non_motor_queue": sum(
                q
                for i, q in enumerate(queues)
                if self._lane_group_types[i] == "non_motor"
            ),
        }
        
        self._prev_action = action
        return next_state, reward, False, False, info
    
    def get_action_mask(self) -> Optional[np.ndarray]:
        """返回动作掩码"""
        signal_status = self._get_signal_status()
        current_phase = signal_status["current_phase"]
        elapsed = signal_status.get("phase_elapsed", 0.0)
        
        mask = np.ones(self.n_actions, dtype=np.float32)
        if elapsed < self.phase_min_greens[current_phase]:
            mask[:] = 0.0
            mask[current_phase] = 1.0
        return mask
```

---

## ❓ 常见问题

### Q1: 状态向量维度不匹配

**问题**：`RuntimeError: mat1 and mat2 shapes cannot be multiplied`

**原因**：状态向量维度与训练时不一致

**解决**：
1. 检查 `state_dim` 是否正确计算
2. 确保车道组数量与配置一致
3. 确保相位数量与配置一致
4. 打印状态向量形状：`print(state.shape)`

### Q2: 动作索引超出范围

**问题**：`IndexError: list index out of range`

**原因**：动作索引不在 `[0, n_actions-1]` 范围内

**解决**：
1. 检查 `n_actions` 是否正确
2. 在 `step()` 中添加边界检查：
   ```python
   if not (0 <= action < self.n_actions):
       raise ValueError(f"Invalid action: {action}, must be in [0, {self.n_actions-1}]")
   ```

### Q3: 数据源连接失败

**问题**：无法从检测器/信号机读取数据

**解决**：
1. 添加重试机制和超时处理
2. 使用异常捕获，返回默认值或上次状态
3. 添加日志记录，便于调试

### Q4: 状态归一化不合理

**问题**：状态值过大或过小，导致 DQN 性能下降

**解决**：
1. 根据历史数据调整 `normalize_queue` 和 `normalize_delay`
2. 使用统计方法（如 Z-score）归一化
3. 添加状态值范围检查

### Q5: 相位切换延迟

**问题**：信号机响应慢，导致状态读取不准确

**解决**：
1. 在 `step()` 中增加等待时间
2. 使用异步请求，等待确认后再读取状态
3. 添加状态同步机制

---

## 🧪 测试与验证

### 1. 单元测试

测试状态向量构建：

```python
def test_state_build():
    env = RealTrafficEnv(...)
    queues = [10.0] * env.n_lane_groups
    delays = [5.0] * env.n_lane_groups
    state = env._build_state(queues, delays, current_phase=0, elapsed=10.0)
    assert state.shape == (env.state_dim,)
    assert state.dtype == np.float32
```

### 2. 状态对齐测试

与仿真环境对比：

```python
from env.sim_env import SimTrafficEnv

# 仿真环境
sim_env = SimTrafficEnv(...)
sim_state, _ = sim_env.reset()

# 真实环境
real_env = RealTrafficEnv(...)
real_state, _ = real_env.reset()

# 对比状态向量结构
assert sim_state.shape == real_state.shape
assert len(sim_state) == real_env.state_dim
```

### 3. 端到端测试

运行完整循环：

```python
agent = DQNAgent(...)
agent.load("checkpoints/checkpoint_final.pt")

env = RealTrafficEnv(...)
state, info = env.reset()

for step in range(100):
    mask = env.get_action_mask()
    action = agent.select_action(state, explore=False, action_mask=mask)
    next_state, reward, terminated, truncated, info = env.step(action)
    
    print(f"Step {step}: Action={action}, Reward={reward:.2f}")
    
    state = next_state
    if terminated or truncated:
        break
```

### 4. 性能测试

- **延迟测试**：测量从状态读取到动作下发的延迟
- **吞吐测试**：测试每秒可处理的步数
- **稳定性测试**：长时间运行，检查内存泄漏和错误

---

## 📚 参考资源

- **仿真环境实现**：`env/sim_env.py`
- **占位类示例**：`env/real_adapter_stub.py`
- **路口配置格式**：`config/intersection/cross_4arm.yaml`
- **DQN 智能体**：`agent/dqn.py`

---

**最后更新**：2026-02-15
