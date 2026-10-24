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

`check_env.py` 检查悬停平衡、失推坠落、低头后向前加速。`train_hover.py` 用 PPO 训练，权重写到 `runs/hover.pt`（不入库）。默认约几十秒到一两分钟。训练结束时，学到的回报要高于「动作全 0」的基线，并且评估回合的终点离目标点不超过 0.5 m。

## 接口

`rl_aircraft.QuadrotorHoverEnv`

- 观测 12 维：位置误差、世界系速度、机体系重力方向、机体角速度
- 动作 4 维，范围 [-1, 1]
- 目标点 `(0, 0, 1)`，控制周期 0.02 s，每回合固定 8 s
- 坠地、离目标超过 3 m、或机体翻倒（机体 z 轴与世界上方向点积 < 0.2）后，状态冻结，每步奖励为 -1，直到回合结束

## 同类项目

要画面、多机或视距图像时，换下面这些，不必从零写物理：

| 项目 | 适合 |
|------|------|
| [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones) | 本机 PyBullet，单机/多机悬停和轨迹，Gymnasium，可接 Stable-Baselines3 |
| [PyFlyt](https://github.com/jjshoots/PyFlyt) | PyBullet，四旋翼和固定翼 |
| [OmniDrones](https://github.com/btx0424/OmniDrones) | Isaac Sim，GPU 并行，研究向 |
| [safe-control-gym](https://github.com/utiasDSL/safe-control-gym) | 安全强化学习，含四旋翼任务 |

这几个的强化学习接口同样常用 CTBR。本仓库先把这个动作接口和悬停任务在纯 Python 里跑通。
