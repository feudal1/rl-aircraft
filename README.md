# rl-aircraft

本机可训练的四旋翼悬停环境。动作是集体推力 + 机体角速度（CTBR）：第 1 维为 0 时推力等于重力，后 3 维是期望机体角速度。

仿真是刚体加一阶角速度环，只依赖 NumPy / Gymnasium / PyTorch，Windows 上不用 Isaac Sim，也不用 AirSim。

## 运行

```bash
cd rl-aircraft
py -3.12 -m pip install -r requirements.txt
py -3.12 scripts/check_env.py
py -3.12 scripts/train_hover.py
```

`check_env.py` 检查悬停平衡、失推坠落、低头后向前加速，也检查绕柱观测：换一条起终点，目标水平系里的观测不变；矮柱和高柱的俯仰束、顶高不一样；撞上立刻结束。`train_hover.py` 用 PPO 训练悬停，权重写到 `runs/hover.pt`（不入库）。默认约几十秒到一两分钟。训练结束时，学到的回报要高于「动作全 0」的基线，并且评估回合的终点离目标点不超过 0.5 m。

绕柱是另一条策略，不要和悬停混在一次训练里：

```bash
py -3.12 scripts/train_nav.py
```

`train_nav.py` 只学目标水平系里的速度（上限约 1.15 m/s）。`RadarAvoidEnv.action_for_velocity` 再把它变成集体推力和机体角速度。示教页上的雷达推开留在策略外面，自动飞行时当作速度限幅。权重写到 `runs/nav.pt`。默认大约两三分钟。学到的回报要高于「速度全 0」，并且评估时终点要比开局近，高柱地图上也要能到达一部分。

## 接口

`rl_aircraft.QuadrotorHoverEnv`

- 观测 12 维：位置误差、世界系速度、机体系重力方向、机体角速度
- 动作 4 维，范围 [-1, 1]
- 目标点 `(0, 0, 1)`，控制周期 0.02 s，每回合固定 8 s
- 坠地、离目标超过 3 m、或机体翻倒（机体 z 轴与世界上方向点积 < 0.2）后，状态冻结，每步奖励为 -1，直到回合结束

`rl_aircraft.PillarNavEnv`

- 动作 3 维，范围 [-1, 1]，是目标水平系速度，乘上 1.15 m/s 后交给上面的角速度环
- 观测：8 维目标系状态（终点单位向量、水平距离、高度差、目标系速度）、36×4 雷达（水平 10°，俯仰 -30°/-10°/10°/30°，量程 4 m，存的是量程减距离）、最近 4 根柱子在目标系里的相对位置、半径和顶高。超出量程填 0
- 每回合重采样起点、终点和柱子，并留出能飞过的空隙。约两成回合不放柱子
- 奖励是速度在终点方向上的投影；离障碍不到 0.7 m 时再加 `log(间隙)`。到达 0.5 m 内，或撞上、坠地、翻倒，这一步就结束

## 同类项目

要画面、多机或视距图像时，换下面这些，不必从零写物理：

| 项目 | 适合 |
|------|------|
| [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) | 本机 PyBullet，单机/多机悬停和轨迹，Gymnasium，可接 Stable-Baselines3 |
| [PyFlyt](https://github.com/jjshoots/PyFlyt) | PyBullet，四旋翼和固定翼 |
| [OmniDrones](https://github.com/btx0424/OmniDrones) | Isaac Sim，GPU 并行，研究向 |
| [safe-control-gym](https://github.com/utiasDSL/safe-control-gym) | 安全强化学习，含四旋翼任务 |

这几个的强化学习接口同样常用 CTBR。本仓库先把这个动作接口和悬停任务在纯 Python 里跑通。

## 实体机升级规划

此规划与上面的仿真环境分开，当前不是可直接下单的采购清单：

- 机架方向升级为 5 寸碳纤维机架，已购买的 AET 飞控保留。
- 原有 3 寸电机、螺旋桨、电调和电池不适合新机架及载荷，动力系统需重新匹配：2207 电机、5 寸桨、匹配的电调和更大容量/放电能力的电池。具体型号、规格和采购表待整机重量及目标续航明确后再定。
- SLAM 暂按“同步双目 USB 相机 → 二手 Raspberry Pi 4 转发视频 → 地面电脑运行算法”规划，视觉设备预算目标为 1000 元。
- 相机需确认双目硬件同步、可用的标定参数和 UVC 输出；普通双摄不默认满足可靠立体 SLAM 要求。采购前应核实这些条件以及地面端算法兼容性。
- AET 通过独立 MAVLink 数传接收定位并发送控制，与视频链路分开规划。

旧采购表对应的是 3 寸、无 SLAM 方案，不能作为当前动力件采购依据；完成新动力匹配和视觉器件核验前，暂停按旧表采购动力件。
