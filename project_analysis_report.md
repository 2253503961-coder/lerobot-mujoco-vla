# Lerobot-Mujoco 机械臂抓取放置项目 — 深度分析报告

> 分析日期：2026-06-14 | 项目路径：`E:\m1\Lerobot-Mujoco-main-jike`

---

## 一、项目概述

本项目基于 **HuggingFace LeRobot** 框架 + **MuJoCo** 物理引擎，实现了机械臂在桌面场景中的 **视觉-语言-动作（VLA）模仿学习全流程**。核心任务为：根据自然语言指令（如 "Place the red mug on the plate"），将指定颜色的杯子抓取并放置到盘子中。

项目覆盖完整的 **数据采集 → 训练 → 仿真部署** 闭环，支持三种策略模型：
- **ACT (Action-Chunking Transformer)**：基于 Transformer 的离散动作分块预测
- **pi_0**：基于预训练视觉语言模型的动作策略（HuggingFace `lerobot/pi0`）
- **SmolVLA**：轻量级视觉-语言-动作模型（基于 `lerobot/smolvla_base`，500M 参数）

---

## 二、项目整体架构与目录结构

```
Lerobot-Mujoco-main-jike/
├── README.md                       # 项目主文档
├── README copy.md                  # 详细使用说明（含配置示例、GIF动图教程）
├── requirements.txt                # Python 依赖（mujoco 3.1.6, torch 2.6.0, transformers 等）
├── train_model.py                  # 统一训练入口脚本（292行，支持 pi0 / smolvla）
│
├── pi0_omy.yaml                    # pi_0 训练配置 (batch_size=16, steps=20k, chunk_size=5)
├── smolvla_omy.yaml                # SmolVLA 训练配置 (batch_size=4, use_amp=false, steps=20k)
│
├── mujoco_env/                     # 【核心】MuJoCo 仿真环境模块
│   ├── __init__.py                 # 导出 MuJoCoParserClass
│   ├── mujoco_parser.py            # MuJoCo 解析器（4385行，核心基类）
│   ├── y_env.py                    # 基础环境类 SimpleEnv（单杯子+盘子）
│   ├── y_env2.py                   # 语言条件环境类 SimpleEnv2（红/蓝双杯子+指令）
│   ├── ik.py                       # 逆运动学求解器（基于增广雅可比方法）
│   ├── transforms.py               # 3D 变换工具（旋转矩阵/四元数/欧拉角互转）
│   └── utils.py                    # 通用工具（采样、有限差分、图像处理等）
│
├── asset/                          # 仿真资产文件
│   ├── example_scene_y.xml         # 场景 XML（基础版：1 mug + 1 plate）
│   ├── example_scene_y2.xml        # 场景 XML（语言版：2 mugs + 1 plate）
│   ├── robotis_omy/                # Robotis OMY 6轴机械臂模型（STL网格+XML）
│   ├── objaverse/                  # Objaverse 3D 物体模型（mug_5, mug_6, plate_11）
│   └── tabletop/                   # 桌面场景（地板、桌子、各类物体网格）
│
├── lerobot/                        # LeRobot 框架源码（本地定制版）
│   └── lerobot/
│       ├── common/envs/            # 环境工厂（register gym env）
│       ├── common/policies/        # 策略工厂（pi0/smolvla/act）
│       ├── common/datasets/        # 数据加载（Parquet 格式）
│       ├── configs/                # 配置系统（draccus 数据类）
│       ├── scripts/                # 评估/训练脚本
│       └── templates/              # 模板文件
│
├── demo_data/                      # 基础任务演示数据（parquet 格式）
├── demo_data_language/             # 语言条件任务数据集
├── omy_pnp_language/               # 正式训练数据集
│
├── ckpt/                           # 训练权重（ACT/pi0/SmolVLA checkpoint，约3GB）
├── checkpoints/                    # 训练检查点备份
│
├── SmolVLM2-500M-Video-Instruct/   # SmolVLM2 预训练模型（约7.4GB，含 ONNX 导出）
│
├── 1.collect_data.ipynb            # 教程1：键盘遥操作采集示教数据
├── 2.visualize_data.ipynb          # 教程2：数据可视化回放
├── 3.train.ipynb                   # 教程3：ACT 模型训练
├── 4.deploy.ipynb                  # 教程4：ACT 策略部署
├── 5.language_env.ipynb            # 教程5：语言条件环境数据采集
├── 6.visualize_data.ipynb          # 教程6：语言条件数据可视化
├── 7.pi0.ipynb                     # 教程7：pi_0 策略部署
└── 8.smolvla.ipynb                 # 教程8：SmolVLA 策略部署
```

---

## 三、核心模块详解

### 3.1 MuJoCo 仿真环境 (`mujoco_env/`)

#### 3.1.1 `mujoco_parser.py` — MuJoCo 核心解析器（4385 行）

项目的**基础设施层**，基于 [yet-another-mujoco-tutorial](https://github.com/sjchoi86/yet-another-mujoco-tutorial-v3) 修改而来。

**核心类：**
| 类名 | 职责 |
|------|------|
| `MuJoCoParserClass` | MuJoCo 场景解析与管理核心类 |
| `MuJoCoMinimalViewer` | 基于 GLFW 的轻量级可视化窗口 |
| `MinimalCallbacks` | 鼠标/键盘回调处理基类 |

**关键能力：**
- **XML 场景解析**：自动解析 `.xml` 文件的全部运动学/动力学参数（关节类型/范围/阻尼、刚体质量、几何体、执行器、相机、传感器）
- **关节空间管理**：自动分类 Free/Revolute/Prismatic 关节，维护 qpos/qvel/ctrl 索引映射
- **渲染系统**：支持多相机渲染、RGB Overlay（在渲染窗口角落叠加图像）、1D/2D 曲线图绘制
- **逆运动学辅助**：提供 `get_ik_ingredients()`、`damped_ls()` 等底层 IK 函数
- **交互式扰动**：支持鼠标拖拽对刚体施加力/力矩扰动
- **状态存储恢复**：`store_state()` / `restore_state()` 支持 IK 求解时的状态保护

#### 3.1.2 `y_env.py` — 基础环境 `SimpleEnv`（333 行）

单任务环境：**将唯一的杯子放到盘子上**。

**环境规格：**
| 参数 | 值 |
|------|-----|
| 机械臂 | Robotis OMY 6-DOF + 4-DOF 夹爪控制 |
| 动作空间 | 7维（3平移 + 3旋转 + 1夹爪，eef_pose 模式） |
| 观测类型 | joint_angle / ee_pose / delta_q |
| 相机视角 | agentview + egocentric + sideview |
| reset 机制 | 随机采样物体位置，IK 求解初始末端位姿 |
| 成功判定 | 杯子在盘子上方（xy距离<0.1, z距离<0.6）+ 夹爪张开 + 末端抬高>0.9 |

**键盘遥操作映射：**
| 按键 | 功能 |
|------|------|
| WASD | XY 平面平移 |
| R/F | Z 轴升降 |
| Q/E | 绕 Z 轴倾斜 |
| 方向键 | 绕 X/Y 轴旋转 |
| 空格 | 夹爪开/关切换 |
| Z | 重置环境（丢弃当前 episode） |

#### 3.1.3 `y_env2.py` — 语言条件环境 `SimpleEnv2`（375 行）

在 `SimpleEnv` 基础上扩展为**多物体语言条件任务**。

**扩展能力：**
- 两个杯子（红色 mug_5 + 蓝色 mug_6）+ 一个盘子
- `set_instruction()` 方法随机生成指令（"Place the red/blue mug on the plate"）
- 指令与目标物体的颜色映射（red → body_obj_mug_5, blue → body_obj_mug_6）
- 支持手动指定指令文本（用于部署时按用户输入执行）

#### 3.1.4 `ik.py` — 逆运动学求解器（242 行）

基于 **增广雅可比矩阵 + 阻尼最小二乘法** 的 IK 求解器：

```
核心流程：
1. 初始化 IK 信息（目标位姿：位置 p_trgt / 旋转 R_trgt）
2. 循环迭代：
   a. 计算当前末端与目标的位姿误差
   b. 构建雅可比矩阵 J（多目标可堆叠为增广形式）
   c. 选择相关关节列（支持部分关节 IK）
   d. 阻尼最小二乘求解 dq = J^T(J·J^T + eps·I)^{-1}·err
   e. 更新关节角并裁剪至关节范围
   f. 误差 < 阈值时终止
```

**特点：**
- 支持多目标并联 IK（位置+姿态同时约束）
- 支持 `restore_state` 保护原始状态
- 支持仅使用部分关节求解（`joint_names_for_ik` 参数）
- 可选渲染 IK 迭代过程

#### 3.1.5 `transforms.py` — 3D 变换工具集（257 行）

完整的刚体变换工具库：
| 函数 | 功能 |
|------|------|
| `pr2t` / `t2pr` / `t2p` / `t2r` | 变换矩阵 ↔ 平移/旋转 互转 |
| `rpy2r` / `r2rpy` | 欧拉角 ↔ 旋转矩阵 |
| `r2quat` / `quat2r` | 四元数 ↔ 旋转矩阵 |
| `r2w` | 旋转矩阵 → 角速度向量 |
| `rodrigues` | 轴角 → 旋转矩阵 |
| `get_rotation_matrix_from_two_points` | 两点生成旋转矩阵 |
| `meters2xyz` | 深度图 → 点云 |
| `align_z_axis` | 旋转矩阵 Z 轴对齐 |

#### 3.1.6 `utils.py` — 通用工具库（643 行）

| 关键组件 | 用途 |
|----------|------|
| `ObjectSpawner` | 物体随机生成器（碰撞检测+避让） |
| `sample_xyzs()` | 3D 空间采样（最小距离约束） |
| `finite_difference_matrix()` | 有限差分矩阵（速度/加速度/加加速度） |
| `get_interp_const_vel_traj_nd()` | 恒速轨迹插值 |
| `check_vel_acc_jerk_nd()` | 轨迹平滑度检测 |
| `TicTocClass` | 性能计时器 |
| `add_title_to_img()` | 图像添加标题文字 |
| `rotation_matrix()` | 通用旋转矩阵生成 |

### 3.2 LeRobot 框架集成 (`lerobot/`)

项目本地集成了 LeRobot 框架源码，主要包括：

- **环境工厂** (`common/envs/factory.py`)：通过 `gymnasium.make()` 创建 MuJoCo 环境，支持向量化并行
- **策略工厂** (`common/policies/factory.py`)：统一接口创建 pi0 / smolvla / ACT 策略实例
- **数据集工厂** (`common/datasets/factory.py`)：加载 Parquet 格式的 LeRobot 标准数据集
- **配置系统** (`configs/policies.py`)：基于 `draccus` 的数据类配置管理

### 3.3 训练入口 `train_model.py`（292 行）

统一的命令行训练脚本，核心流程：

```
1. 解析 YAML 配置 → TrainPipelineConfig
2. 初始化 WandB 日志（可选）
3. 加载数据集 → make_dataset(cfg)
4. 创建评估环境 → make_env(cfg.env)（可选）
5. 创建策略模型 → make_policy(cfg)
   - pi0: pretrained_path='lerobot/pi0'
   - smolvla: pretrained_path='lerobot/smolvla_base'
6. 创建优化器 + 学习率调度器
7. 训练循环：
   - 前向传播 + loss 计算
   - AMP 混合精度 + Gradient Scaling
   - 梯度裁剪 (grad_clip_norm)
   - 周期性保存 checkpoint
   - 可选：在线评估
```

**训练配置对比：**

| 配置项 | pi_0 | SmolVLA |
|--------|------|---------|
| batch_size | 16 | 4 |
| chunk_size | 5 | 5 |
| n_action_steps | 5 | 5 |
| steps | 20,000 | 20,000 |
| use_amp | 默认开启 | false（RTX 5060 兼容性） |
| pretrained_path | lerobot/pi0 | lerobot/smolvla_base |
| 数据集 | omy_pnp_language | demo_data_language |

---

## 四、数据流架构

```
                    ┌─────────────────────────┐
                    │   键盘遥操作 (GLFW)       │
                    │   WASD/RF/QE/箭头/空格    │
                    └──────────┬──────────────┘
                               │ action (7维)
                               ▼
┌──────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  MuJoCo 场景 │◄───┤  SimpleEnv.step() │────►│  solve_ik()      │
│  (XML)       │     │  eef_pose → IK    │     │  逆运动学求解     │
└──────┬───────┘     └────────┬─────────┘     └──────────────────┘
       │                      │
       │ 4视角图像 (256×256)   │ state (6维) + action (7维) + obj_init (6/9维)
       │ rgb_agent              │
       │ rgb_ego               ▼
       │ rgb_side     ┌──────────────────┐
       │              │  Parquet 数据集   │
       │              │  fps=20          │
       │              │  observation:     │
       │              │    image + wrist  │
       │              │    state (ee_pose)│
       │              │  action (joint)   │
       │              └────────┬─────────┘
       │                       │ 加载训练
       │                       ▼
       │              ┌──────────────────┐
       │              │  策略模型训练      │
       │              │  ACT / pi0 /      │
       │              │  SmolVLA          │
       │              └────────┬─────────┘
       │                       │ 推理
       │                       ▼
       └─────────────── 仿真部署回放
```

---

## 五、数据集格式

采用 LeRobot 标准的 **Parquet 分块存储**格式：

```
dataset/
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet   # 每个 episode 一个文件
│       └── ...
├── meta/
│   ├── episodes.jsonl               # episode 元信息
│   ├── info.json                    # 数据集全局信息
│   ├── stats.json                   # 归一化统计量
│   └── tasks.jsonl                  # 任务描述（语言指令）
```

**单条数据特征 (20 FPS)：**

| 特征键 | 类型 | 形状 | 说明 |
|--------|------|------|------|
| `observation.image` | uint8 image | (256, 256, 3) | Agent 视角（主相机） |
| `observation.wrist_image` | uint8 image | (256, 256, 3) | Egocentric 视角（腕部相机） |
| `observation.state` | float32 | (6,) | 末端位姿 (x, y, z, roll, pitch, yaw) |
| `action` | float32 | (7,) | 6 关节角 + 1 夹爪命令 |
| `obj_init` | float32 | (6 或 9,) | 物体初始位置（不用于训练） |

---

## 六、模型架构要点

### 6.1 ACT (Action-Chunking Transformer)

- **核心思想**：一次性预测未来 `chunk_size=10` 步的动作序列，减少累积误差
- **架构**：基于 Transformer Encoder-Decoder，以图像特征 + 关节状态为输入
- **部署**：chunk 执行时采用时域集成（temporal ensemble），多帧预测加权平均

### 6.2 pi_0

- **来源**：Physical Intelligence 团队发布的通用机器人策略模型
- **架构**：基于预训练的视觉语言模型
- **微调**：以 `lerobot/pi0` 为起点，在自定义数据集上 fine-tune
- **特点**：天然支持多模态输入（图像 + 语言指令）

### 6.3 SmolVLA (Smol Vision-Language-Action)

- **架构**：SmolVLM2-500M 作为视觉语言 backbone，上接动作预测头
- **参数量**：约 500M（含 7.4GB 预训练权重）
- **特点**：比 pi_0 更轻量，适合消费级 GPU
- **限制**：RTX 5060 上 AMP kernel 不兼容，需关闭混合精度

---

## 七、技术亮点与创新点

### 7.1 多视角视觉系统

- 同时采集 **4 个视角**（Agent/Egocentric/Side/Top），提供丰富的空间信息
- 训练中使用 Agent 视角 + Egocentric 腕部视角作为图像输入
- 渲染窗口通过 RGB Overlay 实时叠加多个相机画面

### 7.2 语言条件任务扩展

- 从单物体单任务 → 多物体语言条件任务的自然演进（`SimpleEnv → SimpleEnv2`）
- 指令随机化：每个 episode 随机选择目标颜色，生成自然语言指令
- 数据集通过 `tasks.jsonl` 持久化语言标注

### 7.3 完整的 IK 闭环

- 动作空间为末端位姿（eef_pose），通过 IK 求解器转换为关节角
- 增广雅可比 + 阻尼最小二乘，支持多目标多约束并行求解
- IK 迭代过程中自动裁剪关节限位，保证物理可行性

### 7.4 模块化设计

- `MuJoCoParserClass` 作为通用基类，提供完整的 MuJoCo 底层封装
- 环境类通过继承和组合方式复用核心能力
- 策略训练入口统一（`train_model.py`），仅通过 YAML 切换模型类型

### 7.5 LeRobot 框架深度集成

- 使用 LeRobot 的标准数据集格式（Parquet）和训练流程
- 遵循 HuggingFace Hub 的模型发布范式（上传至 `Jeongeun/omy_pnp_pi0` 等）
- WandB 日志集成，支持训练过程实时监控

### 7.6 教学友好性

- 8 个 Jupyter Notebook 覆盖完整流程，附带 GIF 动图演示
- 键盘遥操作直观易用（WASD + 方向键）
- README 包含详细的配置示例和常见错误处理

---

## 八、关键文件清单

| 文件 | 行数 | 角色 |
|------|------|------|
| `mujoco_env/mujoco_parser.py` | 4385 | MuJoCo 核心解析器 + GLFW 可视化 |
| `mujoco_env/utils.py` | 643 | 通用工具库 |
| `mujoco_env/y_env2.py` | 375 | 语言条件环境 |
| `mujoco_env/y_env.py` | 333 | 基础环境 |
| `train_model.py` | 292 | 统一训练脚本 |
| `mujoco_env/transforms.py` | 257 | 3D 变换工具 |
| `mujoco_env/ik.py` | 242 | 逆运动学求解器 |
| `lerobot/lerobot/configs/policies.py` | 181 | 策略配置类 |
| `lerobot/lerobot/common/envs/configs.py` | 158 | 环境配置类 |
| `README copy.md` | 316 | 完整教程文档 |

---

## 九、依赖与环境

| 依赖 | 版本 | 用途 |
|------|------|------|
| Python | 3.10 | 运行环境 |
| MuJoCo | 3.1.6 | 物理仿真引擎 |
| PyTorch | 2.6.0 (CUDA 12.4) | 深度学习框架 |
| Transformers | 4.50.3 | HuggingFace 模型库 |
| Datasets | 3.4.1 | HuggingFace 数据集 |
| LeRobot | GitHub main @ specific commit | 机器人学习框架 |
| GLFW | - | 可视化窗口 |
| OpenCV | - | 图像处理 |
| NumPy | - | 数值计算 |

---

## 十、总结

本项目是一个**完整的 VLA 模仿学习全流程演示项目**，具有以下核心价值：

1. **端到端闭环**：从数据采集、训练、到仿真部署的完整链路
2. **多模型支持**：同时支持 ACT、pi_0、SmolVLA 三种策略
3. **语言条件**：从基础抓取任务自然演进到语言指令驱动的多物体选择
4. **工程健壮**：标准化的 IK 求解、碰撞检测、状态管理、配置系统
5. **教学友好**：8 个 Notebook 教程 + 详细文档 + 动图演示

该项目适合作为 **机器人模仿学习入门、VLA 模型微调、MuJoCo 仿真开发** 的参考实现。
