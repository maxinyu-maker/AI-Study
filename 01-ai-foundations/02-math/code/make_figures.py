"""生成数学笔记里的插图，输出到 ../assets/。

运行：python make_figures.py（需要 numpy、scipy、matplotlib）
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy import stats

OUT = Path(__file__).resolve().parent.parent / "assets"
OUT.mkdir(exist_ok=True)

# 配色：固定顺序，不循环
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": ["Hiragino Sans GB", "Arial Unicode MS", "sans-serif"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT2,
    "axes.titlesize": 12,
    "axes.titlecolor": TEXT,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "legend.fontsize": 9,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# 1. 范数的单位圆：L1 菱形、L2 圆、L∞ 正方形
def norm_balls():
    t = np.linspace(0, 2 * np.pi, 400)
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    for p, c, label in [(1, C[0], "L1：|x₁|+|x₂| = 1"), (2, C[1], "L2：x₁²+x₂² = 1"), (np.inf, C[2], "L∞：max(|x₁|,|x₂|) = 1")]:
        x, y = np.cos(t), np.sin(t)
        r = np.linalg.norm(np.stack([x, y]), ord=p, axis=0)
        ax.plot(x / r, y / r, color=c, label=label)
    ax.set_aspect("equal")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.axvline(0, color="#bbbbbb", lw=0.8)
    ax.set_title("到原点距离为 1 的点：三种范数")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=1)
    save(fig, "la-norm-balls.png")


# 2. 常见分布：上排离散（概率质量），下排连续（概率密度）
def distributions():
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6))
    w = 0.26

    ax = axes[0, 0]
    for i, p in enumerate([0.3, 0.7]):
        ax.bar(np.array([0, 1]) + (i - 0.5) * w, stats.bernoulli(p).pmf([0, 1]), width=w, color=C[i], label=f"p={p}")
    ax.set_xticks([0, 1])
    ax.set_ylim(0, 0.95)
    ax.set_title("伯努利分布 B(1, p)")

    ax = axes[0, 1]
    k = np.arange(1, 13)
    for i, p in enumerate([0.2, 0.5]):
        ax.bar(k + (i - 0.5) * w, stats.geom(p).pmf(k), width=w, color=C[i], label=f"p={p}")
    ax.set_title("几何分布 G(p)：第 k 次才首次成功")

    ax = axes[0, 2]
    k = np.arange(0, 31)
    for i, (n, p) in enumerate([(10, 0.5), (30, 0.5), (30, 0.8)]):
        ax.plot(k, stats.binom(n, p).pmf(k), "o-", ms=3.5, lw=1.2, color=C[i], label=f"n={n}, p={p}")
    ax.set_title("二项分布 B(n, p)")

    ax = axes[0, 3]
    k = np.arange(0, 26)
    for i, lam in enumerate([1, 4, 10]):
        ax.plot(k, stats.poisson(lam).pmf(k), "o-", ms=3.5, lw=1.2, color=C[i], label=f"λ={lam}")
    ax.set_title("泊松分布 P(λ)")

    x = np.linspace(-5, 5, 600)
    ax = axes[1, 0]
    for i, (mu, s) in enumerate([(0, 1), (0, 0.5), (2, 1.5)]):
        ax.plot(x, stats.norm(mu, s).pdf(x), color=C[i], label=f"μ={mu}, σ={s}")
    ax.set_title("正态分布 N(μ, σ²)")

    ax = axes[1, 1]
    x = np.linspace(-2.5, 4.5, 1401)
    for i, (a, b) in enumerate([(0, 1), (-1, 3), (-2, 4)]):
        ax.plot(x, stats.uniform(loc=a, scale=b - a).pdf(x), color=C[i], label=f"a={a}, b={b}")
    ax.set_title("均匀分布 U(a, b)")

    ax = axes[1, 2]
    x = np.linspace(0, 6, 600)
    for i, lam in enumerate([0.5, 1, 2]):
        ax.plot(x, stats.expon(scale=1 / lam).pdf(x), color=C[i], label=f"λ={lam}")
    ax.set_title("指数分布 E(λ)")

    # 第 8 格：二项分布 n 大 p 小时接近泊松
    ax = axes[1, 3]
    k = np.arange(0, 13)
    ax.bar(k - w / 2, stats.binom(1000, 0.003).pmf(k), width=w, color=C[0], label="二项 B(1000, 0.003)")
    ax.bar(k + w / 2, stats.poisson(3).pmf(k), width=w, color=C[1], label="泊松 P(3)")
    ax.set_title("n 大 p 小时，二项 ≈ 泊松(λ=np)")

    for ax in [*axes[0], axes[1, 3]]:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes[0]:
        ax.set_ylabel("P(X = k)")
        ax.legend(loc="upper center" if ax is axes[0, 0] else "best")
    for ax in axes[1]:
        ax.legend()
    for ax in axes[1, :3]:
        ax.set_ylabel("密度 f(x)")
    axes[1, 3].set_ylabel("P(X = k)")
    fig.text(0.005, 0.74, "离散", rotation=90, fontsize=13, color=TEXT, va="center")
    fig.text(0.005, 0.27, "连续", rotation=90, fontsize=13, color=TEXT, va="center")
    fig.tight_layout(rect=(0.015, 0, 1, 1))
    save(fig, "prob-distributions.png")


# 3. 二元熵 和 交叉熵损失
def entropy_curves():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    p = np.linspace(1e-4, 1 - 1e-4, 500)
    h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    ax = axes[0]
    ax.plot(p, h, color=C[0])
    ax.scatter([0.5, 0.9], [1.0, 0.469], color=C[0], s=36, zorder=3)
    ax.annotate("p=0.5：1 bit（最不确定）", (0.5, 1.0), xytext=(0.52, 0.86), color=TEXT2, fontsize=9)
    ax.annotate("p=0.9：0.469 bit", (0.9, 0.469), xytext=(0.6, 0.35), color=TEXT2, fontsize=9)
    ax.set_xlabel("硬币正面朝上的概率 p")
    ax.set_ylabel("熵 H（bit）")
    ax.set_title("抛硬币的熵：越难猜，熵越大")

    q = np.linspace(0.01, 1, 500)
    ax = axes[1]
    ax.plot(q, -np.log(q), color=C[1])
    for qq in [0.659, 0.1]:
        ax.scatter([qq], [-np.log(qq)], color=C[1], s=36, zorder=3)
    ax.annotate("q=0.659：0.417", (0.659, 0.417), xytext=(0.6, 1.1), color=TEXT2, fontsize=9)
    ax.annotate("q=0.1：2.303", (0.1, 2.303), xytext=(0.15, 2.8), color=TEXT2, fontsize=9)
    ax.set_xlabel("模型给正确类别的概率 q")
    ax.set_ylabel("损失 −ln q")
    ax.set_title("交叉熵损失：正确答案的概率越低，罚得越重")
    fig.tight_layout()
    save(fig, "info-entropy-ce.png")


# 4. 学习率对梯度下降的影响：f(x) = (x-3)²，从 x=0 出发
def gd_learning_rates():
    f = lambda x: (x - 3) ** 2
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    xs_plot = np.linspace(-4.5, 11, 400)
    for ax, lr, title in zip(axes, [0.1, 0.5, 1.0, 1.1], ["η=0.1：稳步靠近", "η=0.5：一步到位", "η=1.0：来回震荡", "η=1.1：越跳越远（发散）"]):
        x, path = 0.0, [0.0]
        for _ in range(5):
            x = x - lr * 2 * (x - 3)
            path.append(x)
        path = np.array(path)
        ax.plot(xs_plot, f(xs_plot), color="#bbbbbb", lw=1.5)
        ax.plot(path, f(path), "o-", color=C[0], ms=5, lw=1.2)
        ax.scatter([path[0]], [f(path[0])], color=C[1], s=50, zorder=3, label="起点 x=0")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylim(-3, 70)
    axes[0].set_ylabel("f(x) = (x − 3)²")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "opt-gd-lr.png")


# 5. 批量梯度下降 vs 小批量 vs 随机梯度下降：线性回归 y = 2x + 1
def gd_vs_sgd():
    rng = np.random.default_rng(0)
    n = 1000
    X = rng.uniform(-1, 1, n)
    y = 2 * X + 1 + rng.normal(0, 0.1, n)

    def run(batch, steps, lr):
        r = np.random.default_rng(1)
        w = b = 0.0
        path = [(w, b)]
        idx = r.permutation(n)
        pos = 0
        for _ in range(steps):
            if pos + batch > n:
                idx, pos = r.permutation(n), 0
            j = idx[pos:pos + batch]
            pos += batch
            err = w * X[j] + b - y[j]
            w -= lr * 2 * np.mean(err * X[j])
            b -= lr * 2 * np.mean(err)
            path.append((w, b))
        return np.array(path)

    W, B = np.meshgrid(np.linspace(-0.5, 3, 200), np.linspace(-0.5, 2, 200))
    L = ((W[..., None] * X + B[..., None] - y) ** 2).mean(-1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    configs = [(n, 60, 0.3, "批量梯度下降：每步用全部 1000 条"), (32, 60, 0.3, "小批量：每步随机 32 条"), (1, 60, 0.3, "随机梯度下降：每步随机 1 条")]
    for ax, (batch, steps, lr, title), c in zip(axes, configs, C):
        ax.contour(W, B, L, levels=np.geomspace(0.01, 6, 12), colors="#c8c8c8", linewidths=0.8)
        p = run(batch, steps, lr)
        ax.plot(p[:, 0], p[:, 1], "o-", color=c, ms=2.5, lw=1.2)
        ax.scatter([2], [1], marker="*", s=180, color=TEXT, zorder=3, label="最优点 (2, 1)")
        ax.scatter([0], [0], s=40, color=TEXT2, zorder=3, label="起点 (0, 0)")
        ax.set_title(f"{title}（{steps} 步）")
        ax.set_xlabel("w")
        ax.grid(False)
    axes[0].set_ylabel("b")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "opt-gd-vs-sgd.png")


if __name__ == "__main__":
    norm_balls()
    distributions()
    entropy_curves()
    gd_learning_rates()
    gd_vs_sgd()
