# GRSim

用广义相对论模拟“冰冻星悖论”：一个匀质无压球体（Oppenheimer–Snyder 尘埃球）的引力坍缩，以及远处观测者实际看到的画面。

单位制：G = c = M = 1，所有长度和时间都以质量 M 为单位。

![动画](output/frozen_star.gif)

## 运行

```bash
pip install -r requirements.txt
```

```bash
python scripts/make_figures.py
```

```bash
python scripts/make_movie.py
```

```bash
python -m pytest tests
```

两个脚本都可以带一个参数指定初始半径 R0（默认 6，必须大于 3），结果写到 `output/`。

## 物理图像

- **星体表面**从静止开始沿径向测地线下落：R(η) = R0/2·(1+cos η)，τ = √(R0³/8)·(η+sin η)。
  R0 = 6M 时，表面在固有时 τ = 14.83M 穿过视界，在 τ = 16.32M 到达奇点。
- **Schwarzschild 坐标**里表面只在 t → ∞ 时趋近 r = 2M；换成穿越视界的 **Painlevé–Gullstrand 坐标**，同一条世界线在有限时间内平滑穿过视界。“冻结”来自坐标选择和光的传播，不是星体真的停住了。

![时空图](output/spacetime.png)

- **远处观测者**看到表面渐近停在 r = 2M，表面上的时钟停在 14.83M，红移按 exp(t/4M) 增长。

![盘心](output/observer_centre.png)

- **整个星盘**的总光度晚期按 exp(−t/(3√3 M)) 衰减，最后只剩一圈贴着光子球（b = 3√3 M）的细环。程序拟合出的衰减时标是 5.21M，理论值 3√3 = 5.196M。

![图像与光变曲线](output/images_lightcurve.png)

## 方法

外部时空是静态球对称的，所以天空上的像是轴对称的，只需要算强度 I(b, t_obs)（b 是碰撞参数）。

1. `grsim/os_collapse.py`：表面世界线、Schwarzschild 时间、PG 时间、推迟时间 u = t − r\* 和红移的解析表达式。
2. `grsim/raytrace.py`：对每个 b 从无穷远向后积分一条零测地线（x = 1/r，x″ = −x + 3x²），同时积分相对径向光线的额外延迟 H。因为外部时空静态，这一条光线对所有观测时刻通用：t_obs 时刻看到的发射点满足 u_surface(R) + H = t_obs。
3. `grsim/render.py`：把 I(b) 转成二维图像。颜色取温度 T/(1+z) 的黑体色，亮度取 (1+z)⁻⁴。

## 假设与局限

- 表面在自身静止系里各向同性、均匀发光，没有临边昏暗。
- 图像亮度显示的是 I^(1/4)，否则后期太暗看不见；光变曲线是真实的 bolometric 流量。
- 温度低于 1000 K 的黑体色统一显示为 1000 K 的红色。
- 观测者在无穷远；坍缩开始前星体静止在 R0。
- 只处理了星体外部的光线，没有画星体内部的视界形成过程。
- 无压尘埃是理想化模型；带压强的坍缩需要 Misner–Sharp 一类的数值演化，这里没有做。
