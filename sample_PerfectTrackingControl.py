import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import cont2discrete

# サンプリング周期 [s]
ts = 100e-6
tsm = 4.0 * ts  # マルチレート制御時サンプリング周期 [s]

# 機械パラメータ
Jm = 3e-4    # モータイナーシャ [kgm^2]
JL = 12.0    # リンクイナーシャ [kgm^2]
Kc = 6e4     # 減速機剛性 [-]
N = 100.0    # 減速比 [-]

# 時間ベクトル
time = np.arange(0.0, 1.0 + ts * 0.5, ts)
time_multi = np.arange(0.0, 1.0 + tsm * 0.5, tsm)

n = len(time)
n_multi = len(time_multi)

# シミュレーション用データ配列
x = np.zeros((4, n))  # 状態変数 [wm, wL, theta_m, theta_L]
u = np.zeros(n)       # 制御入力（モータトルク）[Nm]

# 軌道生成パラメータ
Amax = 30.0   # 最大加速度 [rad/s^2]
Dmax = 25.0   # 最大減速度 [rad/s^2]
Vmax = 3.0    # 最大速度 [rad/s]
Xref = 1.5    # 移動距離 [rad]

ta = 2.0 * Vmax / Amax                   # 加速時間 [s]
td = 2.0 * Vmax / Dmax                   # 減速時間 [s]
tv = Xref / Vmax - 0.5 * (ta + td)       # 一定速度時間 [s]

# リンク指令データ（マルチレート周期）
X = np.zeros(n_multi)
V = np.zeros(n_multi)
A = np.zeros(n_multi)
J = np.zeros(n_multi)

for k, t in enumerate(time_multi):
    if t < ta:
        w = 2.0 * np.pi / ta
        X[k] = 0.5 * Amax * (0.5 * t**2 + (ta / (2.0 * np.pi))**2 * (np.cos(w * t) - 1.0))
        V[k] = 0.5 * Amax * (t - (ta / (2.0 * np.pi)) * np.sin(w * t))
        A[k] = 0.5 * Amax * (1.0 - np.cos(w * t))
        J[k] = Amax * np.pi / ta * np.sin(w * t)
    elif t < (ta + tv):
        X[k] = 0.25 * Amax * ta**2 + Vmax * (t - ta)
        V[k] = Vmax
        A[k] = 0.0
        J[k] = 0.0
    elif t < (ta + tv + td):
        tau = t - ta - tv
        w = 2.0 * np.pi / td
        X[k] = (
            Vmax * tv
            + 0.25 * Amax * ta**2
            + Vmax * tau
            - 0.5 * Dmax * (0.5 * tau**2 + (td / (2.0 * np.pi))**2 * (np.cos(w * tau) - 1.0))
        )
        V[k] = Vmax - 0.5 * Dmax * (tau - (td / (2.0 * np.pi)) * np.sin(w * tau))
        A[k] = -0.5 * Dmax * (1.0 - np.cos(w * tau))
        J[k] = -Dmax * np.pi / td * np.sin(w * tau)
    else:
        X[k] = Xref
        V[k] = 0.0
        A[k] = 0.0
        J[k] = 0.0

# モータ指令データ
XM = N * (JL / Kc * A + X)
VM = N * (JL / Kc * J + V)

# 連続時間状態方程式
Ac = np.array([
    [0.0,        0.0,       -Kc / (Jm * N**2), Kc / (Jm * N)],
    [0.0,        0.0,        Kc / (JL * N),   -Kc / JL],
    [1.0,        0.0,        0.0,              0.0],
    [0.0,        1.0,        0.0,              0.0],
])
Bc = np.array([[1.0 / Jm], [0.0], [0.0], [0.0]])
Cc = np.array([[0.0, 0.0, 0.0, 1.0]])
Dc = np.array([[0.0]])

# 離散時間状態方程式（ゼロ次ホールド: ZOH）
Ad, Bd, Cd, Dd, _ = cont2discrete((Ac, Bc, Cc, Dc), ts, method="zoh")

# マルチレート（4ステップ分）の状態遷移行列・入力行列
Am = np.linalg.matrix_power(Ad, 4)
Bm = np.hstack([
    np.linalg.matrix_power(Ad, 3) @ Bd,
    np.linalg.matrix_power(Ad, 2) @ Bd,
    Ad @ Bd,
    Bd,
])
BmInv = np.linalg.inv(Bm)

# 目標状態変数データ（4 x n_multi）
xRef = np.vstack([VM, V, XM, X])

# PTC計算（1マルチレート区間あたり4制御ステップ分の入力を生成）
for k in range(n_multi - 1):
    u_multi = BmInv @ (xRef[:, k + 1] - Am @ xRef[:, k])
    u[4 * k : 4 * k + 4] = u_multi.ravel()

# 状態シミュレーション（高速周期 ts）
Bd_vec = Bd.ravel()
for k in range(n - 1):
    x[:, k + 1] = Ad @ x[:, k] + Bd_vec * u[k]

# リンク位置応答とマルチレート時刻での補間
xL = x[3, :]
XL = np.interp(time_multi, time, xL)

# プロット
fig, axes = plt.subplots(3, 1, figsize=(8, 8))

axes[0].plot(time_multi, X, label="Reference")
axes[0].plot(time_multi, XL, label="Response")
axes[0].set_ylabel("Link Position[rad]")
axes[0].grid(True)
axes[0].legend()

axes[1].plot(time_multi, X - XL)
axes[1].set_ylabel("Position Error[rad]")
axes[1].set_ylim([-1e-10, 1e-10])
axes[1].grid(True)

axes[2].plot(time, u)
axes[2].set_ylabel("Motor Torque[Nm]")
axes[2].set_xlabel("Time[s]")
axes[2].grid(True)

plt.tight_layout()
plt.show()