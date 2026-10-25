# rl-aircraft

强化学习飞行器环境。当前是自包含的四旋翼定点悬停（集体推力 + 机体角速度）。

- 先读 `README.md`。
- 用 Python 3.12（本机已有 torch）。依赖见 `requirements.txt`。
- 改环境或训练后先跑 `py -3.12 scripts/check_env.py`。悬停验收看 `scripts/train_hover.py`：学到的回报高于动作全 0，评估终点距离 ≤ 0.5 m。绕柱验收看 `scripts/train_nav.py`：只学目标水平系速度，回报高于速度全 0，评估距离比开局近，高柱地图上要有到达。
- 权重在 `runs/`，不入库。
- 要画面或多机时再接 gym-pybullet-drones，不要把 Isaac / AirSim 当成默认依赖。
