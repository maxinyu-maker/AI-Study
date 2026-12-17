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


# 2a. 离散分布：伯努利、几何、二项、泊松
def discrete_distributions():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    w = 0.3

    ax = axes[0, 0]
    for i, p in enumerate([0.3, 0.7]):
        ax.bar(np.array([0, 1]) + (i - 0.5) * w, stats.bernoulli(p).pmf([0, 1]), width=w, color=C[i], label=f"p={p}")
    ax.set_xticks([0, 1])
    ax.set_ylim(0, 0.95)
    ax.legend(loc="upper center")
    ax.set_title("伯努利分布 B(1, p)：做 1 次，成功记 1")

    ax = axes[0, 1]
    k = np.arange(1, 13)
    for i, p in enumerate([0.2, 0.5]):
        ax.bar(k + (i - 0.5) * w, stats.geom(p).pmf(k), width=w, color=C[i], label=f"p={p}")
    ax.legend()
    ax.set_title("几何分布 G(p)：第 k 次才首次成功")

    ax = axes[1, 0]
    k = np.arange(0, 31)
    for i, (n, p) in enumerate([(10, 0.5), (30, 0.5), (30, 0.8)]):
        ax.plot(k, stats.binom(n, p).pmf(k), "o-", ms=3.5, lw=1.2, color=C[i], label=f"n={n}, p={p}")
    ax.legend()
    ax.set_title("二项分布 B(n, p)：做 n 次，成功 k 次")

    ax = axes[1, 1]
    k = np.arange(0, 26)
    for i, lam in enumerate([1, 4, 10]):
        ax.plot(k, stats.poisson(lam).pmf(k), "o-", ms=3.5, lw=1.2, color=C[i], label=f"λ={lam}")
    ax.legend()
    ax.set_title("泊松分布 P(λ)：平均 λ 次，实际发生 k 次")

    for ax in axes.ravel():
        ax.set_ylabel("P(X = k)")
        ax.set_xlabel("k")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    save(fig, "prob-discrete.png")


# 2b. n 大 p 小时二项分布接近泊松分布
def binom_poisson():
    fig, ax = plt.subplots(figsize=(6, 3.4))
    k = np.arange(0, 13)
    w = 0.38
    ax.bar(k - w / 2, stats.binom(1000, 0.003).pmf(k), width=w, color=C[0], label="二项 B(1000, 0.003)")
    ax.bar(k + w / 2, stats.poisson(3).pmf(k), width=w, color=C[1], label="泊松 P(3)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("k")
    ax.set_ylabel("P(X = k)")
    ax.legend()
    ax.set_title("n 很大、p 很小时，二项分布 ≈ 泊松分布（λ = np = 3）")
    fig.tight_layout()
    save(fig, "prob-binom-poisson.png")


# 2c. 连续分布：正态、均匀、指数，以及正态分布的 68-95-99.7 规则
def continuous_distributions():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))

    ax = axes[0, 0]
    x = np.linspace(-5, 5, 600)
    for i, (mu, s) in enumerate([(0, 1), (0, 0.5), (2, 1.5)]):
        ax.plot(x, stats.norm(mu, s).pdf(x), color=C[i], label=f"μ={mu}, σ={s}")
    ax.legend()
    ax.set_title("正态分布 N(μ, σ²)：μ 定位置，σ 定胖瘦")

    ax = axes[0, 1]
    x = np.linspace(-3.5, 3.5, 700)
    y = stats.norm.pdf(x)
    ax.plot(x, y, color=TEXT2, lw=1.5)
    for k, c, a in [(3, C[0], 0.25), (2, C[0], 0.45), (1, C[0], 0.75)]:
        m = np.abs(x) <= k
        ax.fill_between(x[m], 0, y[m], color=c, alpha=a, lw=0)
    for k, txt, yy in [(1, "68.3%", 0.18), (2, "95.4%", 0.035), (3, "99.7%", 0.006)]:
        ax.annotate(f"±{k}σ：{txt}", (k, yy), xytext=(k + 0.15, yy + 0.05 + (3 - k) * 0.03), color=TEXT2, fontsize=9,
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8))
    ax.set_xticks(range(-3, 4))
    ax.set_xticklabels(["-3σ", "-2σ", "-σ", "μ", "σ", "2σ", "3σ"])
    ax.set_title("正态分布的 68-95-99.7 规则")

    ax = axes[1, 0]
    x = np.linspace(-2.5, 4.5, 1401)
    for i, (a, b) in enumerate([(0, 1), (-1, 3), (-2, 4)]):
        ax.plot(x, stats.uniform(loc=a, scale=b - a).pdf(x), color=C[i], label=f"a={a}, b={b}")
    ax.legend()
    ax.set_title("均匀分布 U(a, b)：区间里每处一样高")

    ax = axes[1, 1]
    x = np.linspace(0, 6, 600)
    for i, lam in enumerate([0.5, 1, 2]):
        ax.plot(x, stats.expon(scale=1 / lam).pdf(x), color=C[i], label=f"λ={lam}")
    ax.legend()
    ax.set_title("指数分布 E(λ)：等多久才发生")

    for ax in axes.ravel():
        ax.set_ylabel("密度 f(x)")
        ax.set_xlabel("x")
    fig.tight_layout()
    save(fig, "prob-continuous.png")


# 2d. 最大似然估计：10 次抛硬币 7 次正面，哪个 p 让这件事最可能发生
def mle_coin():
    p = np.linspace(0, 1, 501)
    lik = p ** 7 * (1 - p) ** 3
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(p, lik, color=C[0])
    for pp in [0.3, 0.5, 0.7, 0.9]:
        v = pp ** 7 * (1 - pp) ** 3
        ax.scatter([pp], [v], color=C[1] if pp == 0.7 else C[0], s=40, zorder=3)
        dx, ha = {0.3: (-0.03, "right"), 0.5: (-0.03, "right"), 0.7: (0.03, "left"), 0.9: (0.03, "left")}[pp]
        ax.annotate(f"p={pp}：{v:.5f}", (pp, v), xytext=(pp + dx, v + 0.00012), ha=ha, color=TEXT if pp == 0.7 else TEXT2, fontsize=9)
    ax.axvline(0.7, color=C[1], lw=1, ls="--")
    ax.set_ylim(0, 0.0029)
    ax.set_xlabel("候选的正面概率 p")
    ax.set_ylabel("出现「7 正 3 反」的概率")
    ax.set_title("最大似然：p = 0.7 时，看到这组数据的可能性最大")
    fig.tight_layout()
    save(fig, "prob-mle.png")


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


# 6. PCA：二维相关数据的主成分方向
def pca():
    rng = np.random.default_rng(0)
    X = rng.multivariate_normal([0, 0], [[3, 1.8], [1.8, 1.6]], 300)
    Xc = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = s ** 2 / (len(X) - 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    ax = axes[0]
    ax.scatter(Xc[:, 0], Xc[:, 1], s=10, color=C[0], alpha=0.45, lw=0)
    for i, c in enumerate([C[1], C[2]]):
        d = Vt[i] * np.sqrt(var[i]) * 2
        ax.annotate("", xy=d, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2))
        ax.text(d[0] * 1.08, d[1] * 1.08 + (0.25 if i == 0 else 0), f"第 {i + 1} 主成分\n方差 {var[i]:.2f}", color=TEXT, fontsize=9,
                ha="left" if d[0] > 0 else "right")
    ax.set_aspect("equal")
    ax.set_xlim(-6, 6)
    ax.set_ylim(-4.5, 4.5)
    ax.set_xlabel("特征 1（已去均值）")
    ax.set_ylabel("特征 2（已去均值）")
    ax.set_title("PCA 找到方差最大的方向 = SVD 的右奇异向量")

    ax = axes[1]
    Z = Xc @ Vt[0]
    ax.scatter(Z, np.zeros_like(Z) + rng.uniform(-0.08, 0.08, len(Z)), s=10, color=C[1], alpha=0.5, lw=0)
    ax.set_ylim(-1, 1)
    ax.set_yticks([])
    ax.set_xlabel("投影到第 1 主成分上的坐标")
    ax.set_title(f"降到 1 维：保留了 {var[0] / var.sum():.0%} 的方差")
    fig.tight_layout()
    save(fig, "la-pca.png")


# 7. 信息论总结：熵的韦恩图 + 交叉熵 = 熵 + KL
def info_summary():
    from matplotlib.patches import Circle
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    ax.add_patch(Circle((-0.55, 0), 1.0, facecolor=C[0], alpha=0.22, edgecolor=C[0], lw=2))
    ax.add_patch(Circle((0.55, 0), 1.0, facecolor=C[1], alpha=0.22, edgecolor=C[1], lw=2))
    ax.text(-1.05, 0, "H(X|Y)\n0.72", ha="center", va="center", fontsize=11, color=TEXT)
    ax.text(1.05, 0, "H(Y|X)\n0.72", ha="center", va="center", fontsize=11, color=TEXT)
    ax.text(0, 0, "I(X;Y)\n0.28", ha="center", va="center", fontsize=11, color=TEXT)
    ax.text(-0.55, 1.12, "H(X) = 1.00", ha="center", fontsize=11, color=C[0])
    ax.text(0.55, -1.22, "H(Y) = 1.00", ha="center", fontsize=11, color=C[1])
    ax.annotate("", xy=(-1.55, -1.45), xytext=(1.55, -1.45), arrowprops=dict(arrowstyle="<->", color=TEXT2, lw=1.2))
    ax.text(0, -1.62, "两个圆合起来：联合熵 H(X,Y) = 1.72", ha="center", va="top", fontsize=10, color=TEXT2)
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.95, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("一对随机变量：天气 X 和带伞 Y（单位 bit）")

    ax = axes[1]
    hp, kl = np.log(2), 0.5108
    ax.barh([1], [hp], color=C[2], height=0.5)
    ax.barh([1], [kl], left=[hp], color=C[3], height=0.5)
    ax.barh([0], [hp + kl], color=C[0], height=0.5)
    ax.text(hp / 2, 1, f"熵 H(P)\n{hp:.3f}", ha="center", va="center", fontsize=10, color=TEXT)
    ax.text(hp + kl / 2, 1, f"KL\n{kl:.3f}", ha="center", va="center", fontsize=10, color=TEXT)
    ax.text((hp + kl) / 2, 0, f"交叉熵 H(P,Q) = {hp + kl:.3f}", ha="center", va="center", fontsize=10, color="white")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["交叉熵", "熵 + KL"])
    ax.set_xlim(0, 1.35)
    ax.set_xlabel("nat")
    ax.grid(False)
    ax.set_title("两个分布：真实 P=[0.5,0.5]，预测 Q=[0.9,0.1]")
    fig.tight_layout()
    save(fig, "info-summary.png")


if __name__ == "__main__":
    norm_balls()
    discrete_distributions()
    binom_poisson()
    continuous_distributions()
    mle_coin()
    entropy_curves()
    gd_learning_rates()
    gd_vs_sgd()
    pca()
    info_summary()
