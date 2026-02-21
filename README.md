# 基于深度学习(DQN)的城区次干道路口「机非混行」动态信号灯优化系统

## 📋 目录

- [系统简介](#系统简介)
- [核心特性](#核心特性)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [项目结构](#项目结构)
- [配置说明](#配置说明)
- [使用指南](#使用指南)
- [系统架构](#系统架构)
- [训练与评估](#训练与评估)
- [实时检测与调灯](#实时检测与调灯)
- [性能优化](#性能优化)
- [真实信号机对接](#真实信号机对接)
- [常见问题](#常见问题)
- [开发与贡献](#开发与贡献)

---

## 🎯 系统简介

本系统面向**城区次干道机非混行路口**，采用**深度强化学习（DQN/Double DQN）**对信号相位进行优化。系统通过仿真或实时检测获取各方向车流状态，由训练好的 DQN 网络输出当前最优相位建议，从而**降低机动车与非机动车延误与排队**，提升路口通行效率。

### 应用场景

- **仿真训练**：在可配置的仿真环境中训练 DQN 智能体，支持多种路口拓扑（十字、T型等）
- **离线评估**：评估已训练模型在不同交通场景下的性能，对比 DQN 与基线策略
- **实时检测**：从视频文件或摄像头实时检测车流，结合 DQN 给出相位建议，可用于动态调整红绿灯
- **真实对接**：预留接口，可对接真实信号机与检测器数据源

---

## ✨ 核心特性

### 1. 深度强化学习优化
- **DQN/Double DQN**：使用深度 Q 网络学习最优相位策略
- **经验回放**：提高样本利用率和训练稳定性
- **Target 网络**：Hard update 或 Soft update（tau）可选
- **梯度裁剪**：防止梯度爆炸，提升训练稳定性
- **Huber Loss**：对异常值更鲁棒

### 2. 机非混行场景支持
- **车道组分类**：区分机动车与非机动车车道组
- **独立奖励权重**：可分别设置机动车与非机动车的延误/排队权重
- **混合放行**：同一相位可同时放行机动车与非机动车

### 3. 灵活的路口配置
- **多种路口类型**：十字路口（cross_4arm）、T型路口（t_shape）等
- **可配置相位**：支持自定义相位、最小绿灯时间、黄灯时间
- **车道组映射**：灵活的车道组到相位的映射关系

### 4. 多种训练数据源
- **泊松随机到达**：默认使用泊松分布模拟车辆到达
- **数据集注入**：支持从 CSV 文件按步注入真实到达量（如 BIT-Vehicle 数据集）
- **到达率配置**：可按车道组配置不同的到达率

### 5. 实时检测与可视化
- **YOLO 检测**：支持 YOLOv8/YOLOv5 深度学习检测（车辆、行人、非机动车）
- **背景减除**：无需额外依赖的轻量级检测方法
- **实时相位建议**：DQN 实时推理，给出最优相位建议
- **可视化界面**：CustomTkinter 现代化界面，实时显示检测结果与相位分布

### 6. 性能优化
- **多档位性能模式**：auto/low/medium/high，自动适配硬件资源
- **资源限制**：自动限制 PyTorch 线程数、batch size、buffer size，避免占满 CPU/GPU
- **检测优化**：根据性能档位调整检测帧率、分辨率、推理频率

### 7. 工程化特性
- **断点续训**：支持从 checkpoint 恢复训练
- **周期评估**：训练过程中定期评估策略性能
- **早停机制**：根据评估指标自动停止训练
- **指标导出**：训练指标导出为 CSV，便于分析
- **健康检查**：一键检查环境依赖与配置

---

## 🔧 环境要求

### 系统要求
- **操作系统**：Windows 10/11、Linux、macOS
- **Python**：3.8 或更高版本（推荐 3.9+）
- **内存**：建议 8GB 以上（训练时建议 16GB+）
- **GPU**：可选，支持 CUDA 的 NVIDIA GPU（训练时推荐）

### Python 依赖

核心依赖：
- `numpy>=1.20.0,<2`（**注意**：必须 <2.0，与 OpenCV 兼容）
- `scipy>=1.7.0`
- `PyYAML>=5.4`
- `torch>=1.9.0`（推荐 1.12+，支持 CUDA）
- `torchvision>=0.10.0`

界面与可视化：
- `matplotlib>=3.4.0`
- `opencv-python>=4.5.0`
- `Pillow>=8.0.0`
- `customtkinter>=5.2.0`（可选，未安装时使用系统 Tkinter）

检测与工具：
- `ultralytics>=8.0.0`（可选，YOLO 检测需要）
- `psutil>=5.9.0`
- `tqdm>=4.64.0`
- `pandas>=1.4.0`

### 安装依赖

```bash
# 克隆项目（如果有）
git clone <repository-url>
cd <project-directory>

# 安装依赖
pip install -r requirements.txt

# 如果已安装 NumPy 2.x，需要降级
pip install "numpy<2"
```

### 一键环境自检（推荐）

在项目根目录执行：

```bash
python health_check.py
```

脚本会检查：
- ✅ NumPy 版本（必须 <2.0）
- ✅ OpenCV 是否安装
- ✅ PyTorch 是否安装及 CUDA 支持
- ✅ Ultralytics YOLO 是否安装
- ✅ CustomTkinter 是否安装
- ✅ 配置文件是否存在
- ✅ 检查点目录是否可写

并输出修复建议。

---

## 🚀 快速开始

### 1. 环境检查

```bash
python health_check.py
```

### 2. 启动桌面界面（推荐）

```bash
python run_gui.py
```

界面包含四个标签页：
- **训练**：选择配置，开始训练，查看日志与进度
- **评估**：选择模型，运行评估，查看性能指标与曲线
- **实时检测与调灯**：选择视频/摄像头，实时检测并给出相位建议
- **关于**：系统说明与使用指南

### 3. 命令行训练（可选）

```bash
# 使用默认配置
python train.py

# 指定配置文件
python train.py config/train.yaml
```

### 4. 评估模型

```bash
python evaluate.py checkpoints/checkpoint_final.pt -n 10 --seed 123
```

---

## 📁 项目结构

```
.
├── README.md                    # 本文件
├── requirements.txt             # Python 依赖列表
├── health_check.py              # 环境自检脚本
│
├── config/                      # 配置文件目录
│   ├── train.yaml              # 训练配置（超参、奖励权重等）
│   ├── train_short.yaml        # 短训练配置（快速测试）
│   ├── train_cross_peak.yaml   # 十字路口高峰场景预设
│   ├── train_t_shape.yaml      # T型路口预设
│   └── intersection/           # 路口拓扑配置
│       ├── cross_4arm.yaml     # 标准十字路口（4相位）
│       └── t_shape.yaml        # T型路口
│
├── env/                         # 环境模块
│   ├── base.py                 # 环境抽象接口（TrafficSignalEnvBase）
│   ├── sim_env.py              # 仿真环境实现
│   ├── traffic_state.py        # 交通状态管理（队列、延误、相位）
│   ├── config_loader.py        # 配置加载器
│   ├── data_loader.py          # 数据集加载（CSV 注入）
│   └── real_adapter_stub.py    # 真实对接占位类
│
├── agent/                       # 智能体模块
│   ├── dqn.py                  # DQN 智能体（Q网络、训练、推理）
│   └── replay_buffer.py       # 经验回放缓冲区
│
├── gui/                         # 图形界面模块
│   ├── app_ctk.py              # CustomTkinter 主界面
│   ├── app.py                  # Tkinter 备用界面
│   ├── train_runner.py         # 训练线程运行器
│   ├── eval_runner.py          # 评估线程运行器
│   ├── detection_runner.py      # 实时检测运行器（YOLO/背景减除）
│   └── styles.py               # 界面样式
│
├── utils/                       # 工具模块
│   └── resource_profile.py     # 性能档位与资源限制
│
├── data/                        # 数据目录
│   ├── traffic.csv             # 转换后的交通数据（CSV）
│   ├── convert_to_traffic_csv.py  # 数据集转换脚本
│   └── verify_dataset.py       # 数据集验证脚本
│
├── checkpoints/                 # 模型检查点目录（训练生成）
│   ├── checkpoint_10000.pt
│   ├── checkpoint_best.pt
│   └── checkpoint_final.pt
│
├── train.py                     # 训练入口脚本
├── evaluate.py                  # 评估入口脚本
├── run_gui.py                   # GUI 启动脚本
│
└── interface/                   # 真实信号机对接
    └── README.md               # 对接说明文档
```

---

## ⚙️ 配置说明

### 训练配置（`config/train.yaml`）

```yaml
# 路口配置路径
intersection: intersection/cross_4arm.yaml

# 性能档位：auto/low/medium/high
resource:
  mode: auto

# 训练超参数
training:
  total_steps: 100000           # 总训练步数
  learning_rate: 0.0003         # 学习率
  gamma: 0.99                    # 折扣因子
  batch_size: 128                # 批次大小
  buffer_size: 100000            # 经验回放缓冲区大小
  target_update_freq: 500        # Target 网络更新频率（hard update）
  double_dqn: true               # 是否使用 Double DQN
  grad_clip_norm: 10.0           # 梯度裁剪阈值
  tau: null                      # Soft update 系数（null 表示 hard update）
  epsilon_start: 1.0             # 初始探索率
  epsilon_end: 0.05              # 最终探索率
  epsilon_decay_steps: 80000     # 探索率衰减步数
  seed: 42                       # 随机种子

# 网络结构
network:
  hidden_dims: [128, 128]        # 隐藏层维度

# 奖励权重
reward:
  weight_delay_motor: 1.0        # 机动车延误权重
  weight_delay_non_motor: 1.0    # 非机动车延误权重
  weight_queue_motor: 0.5        # 机动车排队权重
  weight_queue_non_motor: 0.5    # 非机动车排队权重
  phase_switch_penalty: 0.1       # 相位切换惩罚

# 仿真参数
step_seconds: 5                  # 每步秒数
arrival_rate_per_lane_group: 0.15  # 每车道组到达率（泊松）

# 数据集训练（可选）
data:
  path: data/traffic.csv          # CSV 数据路径（null 表示使用泊松）
  episode_column: episode         # Episode 列名
  step_column: step              # Step 列名
  max_steps_per_episode: null    # 单 episode 最大步数

# 输出配置
output:
  checkpoint_dir: checkpoints    # 检查点保存目录
  log_interval: 500              # 日志打印间隔
  eval_interval: 5000            # 评估间隔
  save_interval: 10000           # 检查点保存间隔
```

### 路口配置（`config/intersection/cross_4arm.yaml`）

```yaml
# 路口基本信息
name: cross_4arm
type: cross                      # 路口类型：cross/t_shape
min_green_time: 5                # 全局最小绿灯时间（秒）
yellow_time: 3                   # 黄灯时间（秒）

# 进口道定义
approaches:
  - id: N                        # 方向ID（N/S/E/W）
    name: 北
    motor_lanes: 2               # 机动车道数
    non_motor_lanes: 1           # 非机动车道数
  # ... 其他方向

# 车道组定义
lane_groups:
  - id: N_through_motor          # 车道组ID
    approach_id: N               # 所属进口道
    movement: through            # 流向：through/left/right
    vehicle_type: motor          # 车辆类型：motor/non_motor
  # ... 其他车道组

# 相位定义
phases:
  - id: 0                        # 相位ID（从0开始）
    name: 东西直行               # 相位名称
    lane_group_ids:              # 该相位放行的车道组
      - E_through_motor
      - W_through_motor
      - E_through_nm
      - W_through_nm
    min_green: 5                 # 该相位最小绿灯时间
  # ... 其他相位

# 仿真参数
simulation:
  arrival_rates: null            # 按车道组的到达率（null 表示使用全局）
  rate_unit: per_second          # 速率单位：per_step/per_second
  saturation_flow_motor: 0.5     # 机动车饱和流率（每步）
  saturation_flow_non_motor: 0.6 # 非机动车饱和流率（每步）
```

### 性能档位说明

| 档位 | CPU线程 | GPU使用 | Batch Size | Buffer Size | 检测FPS | 分辨率 |
|------|---------|---------|------------|-------------|---------|--------|
| `low` | ≤2 | 强制CPU | ≤24 | ≤15K | 3 | 640×480 |
| `medium` | ≤4 | 自动 | ≤48 | ≤35K | 8 | 800×600 |
| `high` | ≤8 | 自动 | 128 | 100K | 15 | 960×720 |
| `auto` | 自动检测 | 自动检测 | 根据硬件 | 根据硬件 | 根据硬件 | 根据硬件 |

---

## 📖 使用指南

### 桌面界面使用

#### 1. 训练

1. 打开界面，切换到「训练」标签页
2. 选择「性能模式」（auto/省电/平衡/高性能）
3. 选择「训练配置」（如 `train.yaml`、`train_short.yaml`）
4. 点击「开始训练」
5. 在日志区域查看训练进度，进度条显示完成百分比
6. 可随时点击「停止训练」中断训练
7. 训练完成后，检查点保存在 `checkpoints/` 目录

**训练输出**：
- `checkpoints/checkpoint_XXXXX.pt`：定期保存的检查点
- `checkpoints/checkpoint_best.pt`：评估指标最优的检查点
- `checkpoints/checkpoint_final.pt`：最终检查点
- `checkpoints/train_metrics.csv`：训练指标（步数、奖励、延误等）

#### 2. 评估

1. 切换到「评估」标签页
2. 选择「模型文件」（从 `checkpoints/` 选择 `.pt` 文件）
3. 选择「训练配置」（与训练时一致）
4. 选择「Episode 数」（如 10、20）
5. 可选：选择「Preset 场景」（如高峰场景）
6. 点击「开始评估」
7. 查看结果：
   - **文本结果**：平均奖励、排队、延误（DQN vs 基线）
   - **曲线图**：奖励、机动车延误、非机动车延误随 Episode 变化
   - **相位分布图**：DQN 与基线策略的相位使用对比

#### 3. 实时检测与调灯

1. 切换到「实时检测与调灯」标签页
2. 选择「性能模式」
3. 选择「检测方法」：
   - **YOLO检测**：深度学习检测（需安装 ultralytics）
   - **背景减除**：轻量级检测（无需额外依赖）
4. 选择「输入源」：
   - **视频文件**：点击「选择视频...」选择本地视频
   - **摄像头**：选择摄像头编号（通常为 0）
5. 选择「信号灯模型」（已训练的 `.pt` 文件）
6. 可选：选择「YOLO模型」（自定义 YOLO 权重，默认使用 yolov8n.pt）
7. 点击「开始检测」
8. 查看结果：
   - **画面**：检测到的目标（彩色框）、当前建议相位
   - **右侧信息**：
     - 当前建议相位
     - DQN 决策流程
     - 检测状态（后端类型、FPS）
     - 检测分类（各类别数量）
     - **相位使用分布（实时）**：各相位使用次数柱状图

---

### 命令行使用

#### 训练

```bash
# 使用默认配置
python train.py

# 指定配置文件
python train.py config/train.yaml

# 使用短训练配置（快速测试）
python train.py config/train_short.yaml
```

训练过程中会：
- 每 `log_interval` 步打印日志（步数、奖励、探索率等）
- 每 `eval_interval` 步运行评估，保存最优模型
- 每 `save_interval` 步保存检查点

#### 评估

```bash
# 基本用法
python evaluate.py checkpoints/checkpoint_final.pt

# 指定 Episode 数
python evaluate.py checkpoints/checkpoint_final.pt -n 20

# 指定配置和种子
python evaluate.py checkpoints/checkpoint_final.pt --config config/train.yaml --seed 123
```

输出示例：
```
Episode 1/10: Reward=-123.45, Motor Queue=2.34, Non-Motor Queue=1.23
...
平均奖励: -115.67
机动车排队(每步): 2.12
非机动车排队(每步): 1.15
机动车延误(每步): 3.45
非机动车延误(每步): 2.78
```

---

## 🏗️ 系统架构

### 核心模块

#### 1. 环境模块（`env/`）

- **`base.py`**：抽象接口 `TrafficSignalEnvBase`，定义状态、动作、奖励语义
- **`sim_env.py`**：仿真环境 `SimTrafficEnv`，实现泊松到达、相位放行、奖励计算
- **`traffic_state.py`**：交通状态管理，维护队列、延误、相位状态
- **`config_loader.py`**：YAML 配置加载与解析
- **`data_loader.py`**：CSV 数据集加载与按步注入

#### 2. 智能体模块（`agent/`）

- **`dqn.py`**：DQN 智能体
  - `QNetwork`：MLP Q 网络
  - `DQNAgent`：训练、推理、经验回放
  - 支持 Double DQN、Target 网络、梯度裁剪、Huber Loss
- **`replay_buffer.py`**：经验回放缓冲区（FIFO）

#### 3. 界面模块（`gui/`）

- **`app_ctk.py`**：CustomTkinter 主界面（训练/评估/检测/关于）
- **`train_runner.py`**：后台训练线程，通过队列与界面通信
- **`eval_runner.py`**：后台评估线程，支持基线对比
- **`detection_runner.py`**：实时检测线程
  - YOLO 检测（YOLOv8/YOLOv5）
  - 背景减除检测
  - 区域计数 → 状态向量 → DQN 推理 → 相位建议

#### 4. 工具模块（`utils/`）

- **`resource_profile.py`**：性能档位检测与资源限制

### 数据流

#### 训练流程

```
配置文件 → SimTrafficEnv → 状态向量 → DQNAgent.select_action() → 动作
    ↓                                                              ↓
奖励计算 ← SimTrafficEnv.step() ← 下一状态 ← 环境执行动作
    ↓
经验回放缓冲区 → DQNAgent.train() → Q网络更新
```

#### 检测流程

```
视频/摄像头 → OpenCV → 帧
    ↓
YOLO/背景减除 → 区域检测 → 各方向计数
    ↓
build_state_from_counts() → 状态向量（12维排队 + 12维延误 + 4维相位onehot + 1维时间）
    ↓
DQNAgent.select_action(explore=False) → 相位建议
    ↓
界面显示（相位名称、使用分布）
```

### 状态向量结构

状态向量维度 = `n_lane_groups * 2 + n_phases + 1`

示例（十字路口，12个车道组，4个相位）：
- `[0:12]`：各车道组排队长度（归一化）
- `[12:24]`：各车道组平均延误（归一化）
- `[24:28]`：当前相位 one-hot（4维）
- `[28]`：当前相位已持续时间（归一化）

**总计 29 维**

---

## 🎓 训练与评估

### 训练策略

#### 探索策略
- **ε-greedy**：初始探索率 1.0，线性衰减至 0.05
- **动作掩码**：最小绿灯未满时，禁止切换到其他相位

#### 奖励设计
- **延误惩罚**：`-weight_delay_motor * motor_delay - weight_delay_non_motor * non_motor_delay`
- **排队惩罚**：`-weight_queue_motor * motor_queue - weight_queue_non_motor * non_motor_queue`
- **切换惩罚**：`-phase_switch_penalty`（切换相位时）
- **总奖励**：上述三项之和（通常为负值）

#### 训练技巧
1. **学习率**：推荐 0.0003-0.0005，过大易不稳定
2. **批次大小**：根据硬件选择，低配 24-48，高配 128
3. **缓冲区大小**：建议 ≥50000，越大越稳定
4. **Target 更新**：Hard update（freq=500）或 Soft update（tau=0.01）
5. **梯度裁剪**：推荐 10.0，防止梯度爆炸
6. **探索衰减**：建议在总步数的 60-80% 完成衰减

### 评估指标

- **平均奖励**：Episode 平均累积奖励
- **机动车排队**：每步平均机动车排队长度
- **非机动车排队**：每步平均非机动车排队长度
- **机动车延误**：每步平均机动车延误
- **非机动车延误**：每步平均非机动车延误
- **相位使用分布**：各相位使用次数统计

### 基线策略

评估时会运行**简单轮询策略**作为基线：
- 满足最小绿灯约束后，切换到下一个可用相位
- 用于对比 DQN 的性能提升

---

## 🎥 实时检测与调灯

### 检测方法

#### 1. YOLO 检测（推荐）

**优点**：
- 高精度，可区分车辆、行人、非机动车
- 支持 YOLOv8 和 YOLOv5

**使用**：
1. 安装 ultralytics：`pip install ultralytics`
2. 选择「YOLO检测」
3. 可选：选择自定义 YOLO 权重（默认使用 yolov8n.pt）

**检测类别**：
- `person`：行人
- `bicycle`：自行车
- `car`：汽车
- `motorcycle`：摩托车
- `bus`：公交车
- `truck`：卡车

#### 2. 背景减除检测

**优点**：
- 无需额外依赖
- 轻量级，适合低配设备

**原理**：
- 使用 MOG2 背景减除算法
- 检测运动目标（无法区分类别）

### 区域划分

画面按比例划分为 4 个区域（对应 4 个方向）：
- **N（北）**：`(0.25, 0.0, 0.75, 0.35)`
- **S（南）**：`(0.25, 0.65, 0.75, 1.0)`
- **E（东）**：`(0.65, 0.25, 1.0, 0.75)`
- **W（西）**：`(0.0, 0.25, 0.35, 0.75)`

检测到的目标按**中心点**落入的区域进行计数。

### 状态映射

4 个方向的计数映射到 12 维排队向量：
- 每个方向按比例分配：直行机动车 45%、左转机动车 30%、直行非机动车 25%
- 示例：北方向检测到 10 辆车 → `N_through_motor=4.5, N_left_motor=3.0, N_through_nm=2.5`

### 推理频率

- **默认**：每帧推理（`inference_every_n=1`）
- **低性能模式**：每 2 帧推理一次
- 可通过性能档位自动调整

---

## ⚡ 性能优化

### 性能档位

系统根据硬件自动检测或手动选择性能档位：

| 档位 | 适用场景 | CPU线程 | GPU | Batch | Buffer |
|------|---------|---------|-----|-------|--------|
| `low` | 低配设备、省电模式 | ≤2 | 强制CPU | ≤24 | ≤15K |
| `medium` | 中等配置、平衡模式 | ≤4 | 自动 | ≤48 | ≤35K |
| `high` | 高性能设备 | ≤8 | 自动 | 128 | 100K |
| `auto` | 自动检测 | 自动 | 自动 | 自动 | 自动 |

### 资源限制

系统会自动限制：
- **PyTorch 线程数**：避免占满 CPU
- **Batch Size**：根据内存和 GPU 显存
- **Buffer Size**：根据内存
- **检测帧率**：根据 CPU/GPU 性能
- **检测分辨率**：根据性能档位

### 训练优化建议

1. **使用 GPU**：训练速度提升 5-10 倍
2. **调整批次大小**：GPU 显存充足时可增大 batch_size
3. **使用数据集**：真实数据训练效果更好
4. **早停机制**：避免过拟合
5. **周期评估**：及时保存最优模型

---

## 🔌 真实信号机对接

详细说明见 [`interface/README.md`](interface/README.md)。

### 快速对接步骤

1. **实现接口**：继承 `env.base.TrafficSignalEnvBase`
2. **状态对齐**：保证状态向量维度、顺序、量纲与仿真一致
3. **动作下发**：在 `step()` 中将动作映射为信号机协议
4. **加载模型**：直接使用训练好的 checkpoint

### 占位类

`env/real_adapter_stub.py` 提供了占位类 `RealTrafficEnvStub`，可作为实现模板。

---

## ❓ 常见问题

### Q1: NumPy 版本错误

**问题**：`ImportError: numpy 2.x is not supported`

**解决**：
```bash
pip install "numpy<2"
```

### Q2: CUDA 不可用

**问题**：训练时显示 `device=cpu`，速度慢

**解决**：
1. 检查 CUDA 是否安装：`nvidia-smi`
2. 安装 CUDA 版本的 PyTorch：
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```

### Q3: YOLO 检测不出目标

**问题**：检测画面中没有框或数量为 0

**解决**：
1. 检查视频/摄像头是否正常
2. 尝试降低置信度阈值（代码中已设置为 0.08）
3. 检查画面是否包含车辆/行人
4. 尝试使用背景减除方法

### Q4: 训练不收敛

**问题**：奖励一直下降或不稳定

**解决**：
1. 降低学习率（如 0.0001）
2. 增大缓冲区大小
3. 检查奖励权重是否合理
4. 使用 Double DQN（`double_dqn: true`）
5. 启用梯度裁剪（`grad_clip_norm: 10.0`）

### Q5: 检测画面卡顿

**问题**：实时检测时画面更新慢

**解决**：
1. 选择「高性能」模式
2. 降低检测分辨率（修改 `max_width`、`max_height`）
3. 增加推理间隔（`inference_every_n=2`）
4. 使用背景减除而非 YOLO

### Q6: 模型加载失败

**问题**：`RuntimeError: Error(s) in loading state_dict`

**解决**：
- 系统已支持从 checkpoint 自动推断网络结构
- 确保 checkpoint 与当前配置的路口类型一致
- 检查 `hidden_dims` 是否匹配

---

## 🤝 开发与贡献

### 代码规范

- **Python 风格**：遵循 PEP 8
- **类型提示**：使用类型注解
- **文档字符串**：模块、类、函数需有 docstring

### 扩展开发

#### 添加新路口类型

1. 在 `config/intersection/` 创建新的 YAML 配置
2. 定义 `approaches`、`lane_groups`、`phases`
3. 在 `config/train.yaml` 中引用

#### 添加新检测方法

1. 在 `gui/detection_runner.py` 中添加检测函数
2. 在 `run_detection_loop()` 中集成
3. 在界面中添加选项

#### 自定义奖励函数

1. 修改 `env/sim_env.py` 中的 `_compute_reward()`
2. 更新 `config/train.yaml` 中的奖励权重

### 测试

```bash
# 环境自检
python health_check.py

# 短训练测试
python train.py config/train_short.yaml

# 评估测试
python evaluate.py checkpoints/checkpoint_final.pt -n 5
```


