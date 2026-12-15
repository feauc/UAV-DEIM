"""Vector masters for the two method figures, with matched Chinese and English geometry."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "paper_figures" / "diagrams"
OUT.mkdir(exist_ok=True, parents=True)
plt.rcParams.update({"font.family": ["DejaVu Sans"], "pdf.fonttype": 42})
INK, BLUE, JADE = "#1d3346", "#285980", "#126b69"
PALE, GREEN, TAN = "#eaf1f7", "#e1f1ed", "#f6ede3"


def draw(zh, number):
    def tr(c, e):
        return c if zh else e

    fig, ax = plt.subplots(figsize=(12.6, 6.4))
    fig.subplots_adjust(0.01, 0.02, 0.99, 0.98)
    ax.set(xlim=(0, 14), ylim=(0, 7))
    ax.axis("off")

    def box(x, y, w, h, s, color=PALE, fs=13):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.015,rounding_size=.08",
                facecolor=color,
                edgecolor=INK,
                linewidth=1.1,
                zorder=3,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            s,
            fontsize=fs,
            ha="center",
            va="center",
            color=INK,
            linespacing=1.27,
            zorder=4,
        )

    def edge(*pts, color=BLUE):
        xs, ys = zip(*pts)
        ax.plot(xs[:-1], ys[:-1], lw=1.35, color=color, zorder=1)
        ax.add_patch(
            FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.35,
                color=color,
                zorder=2,
                shrinkA=0,
                shrinkB=1,
            )
        )

    if number == 1:
        for x, s in [
            (1.25, tr("骨干输出", "Backbone outputs")),
            (4.02, tr("混合编码器", "Hybrid encoder")),
            (7.15, tr("双向特征融合", "Bidirectional fusion")),
            (11.55, tr("查询与解码", "Queries and decoding")),
        ]:
            ax.text(x, 6.69, s, ha="center", fontsize=15, fontweight="bold", color=INK)
        for y, c, size, stride in [(5.0, "C5", 32, 32), (3.28, "C4", 64, 16), (1.56, "C3", 128, 8)]:
            box(
                0.13,
                y,
                2.25,
                1.02,
                c + "  ·  " + tr("步长", "stride") + " " + str(stride) + "\n" + f"{size} × {size}",
                GREEN if c == "C3" else PALE,
            )
            s = tr("128 通道投影", "128-ch projection")
            if c == "C5":
                s += "\n" + tr("尺度内注意力", "Intra-scale attention")
            box(2.95, y, 2.25, 1.02, s, fs=12)
            edge((2.38, y + 0.51), (2.95, y + 0.51))
        box(
            5.84,
            3.28,
            2.65,
            1.02,
            "DGAF  P5 → P4\n" + tr("拼接与融合", "Concatenate + fuse"),
            TAN,
            12,
        )
        box(
            5.84,
            1.56,
            2.65,
            1.02,
            "DGAF  P4 → P3\n" + tr("拼接与融合", "Concatenate + fuse"),
            TAN,
            12,
        )
        edge((5.2, 5.51), (7.15, 5.51), (7.15, 4.3))
        edge((5.2, 3.79), (5.84, 3.79))
        edge((7.15, 3.28), (7.15, 2.58))
        edge((5.2, 2.07), (5.84, 2.07))
        box(
            5.84, 0.15, 2.65, 0.9, tr("自底向上 PAN", "Bottom-up PAN") + "\nP3 · P4 · P5", GREEN, 12
        )
        edge((7.15, 1.56), (7.15, 1.05))
        edge((7.15, 5.51), (8.92, 5.51), (8.92, 0.58), (8.49, 0.58))
        edge((8.49, 3.79), (8.72, 3.79), (8.72, 0.83), (8.49, 0.83))
        box(
            10.05,
            4.96,
            3.16,
            1.06,
            tr("候选分类与框预测", "Proposal scores and boxes") + "\nTAQS  ·  Top 300",
            GREEN,
            12,
        )
        box(
            10.05,
            2.78,
            3.16,
            1.1,
            tr("三层解码器", "Three-layer decoder")
            + "\n"
            + tr("多尺度交叉注意力", "Multiscale cross-attention"),
            fs=12,
        )
        box(10.05, 0.65, 3.16, 0.87, tr("类别与检测框", "Classes and boxes"), fs=13)
        edge((8.49, 0.38), (9.46, 0.38), (9.46, 5.49), (10.05, 5.49), color=JADE)
        edge((9.46, 3.32), (10.05, 3.32), color=JADE)
        edge((11.63, 4.96), (11.63, 3.88))
        edge((11.63, 2.78), (11.63, 1.52))
    else:
        box(0.15, 5.25, 1.6, 0.84, tr("高层特征 H", "High-level H"))
        box(2.26, 5.25, 1.85, 0.84, tr("最近邻上采样", "Nearest upsample"), fs=12)
        box(4.65, 5.25, 0.93, 0.84, "U", GREEN)
        box(0.15, 2.91, 1.6, 0.84, tr("细节特征 L", "Lateral L"))
        box(3.06, 2.7, 2.21, 1.27, tr("引导特征 Z", "Guidance Z") + "\n1×1 + 3×3\nGN · SiLU", fs=12)
        box(
            6.03,
            3.63,
            2.07,
            1.0,
            tr("偏移头 · 2 通道", "Offset head · 2 ch") + "\n3×3 · d tanh",
            TAN,
            11,
        )
        box(
            6.03,
            1.98,
            2.07,
            1.0,
            tr("门控头 · 1 通道", "Gate head · 1 ch") + "\n1×1 · sigmoid",
            TAN,
            11,
        )
        box(
            8.87,
            4.98,
            2.30,
            1.12,
            tr("双线性采样 A", "Bilinear sample A") + "\n" + r"$G + \Delta_{\rm norm}$",
            fs=12,
        )
        box(
            8.87,
            2.95,
            2.30,
            1.02,
            tr("门控差分 E", "Gated difference E") + "\n" + r"$g\,\odot\,(A-U)$",
            GREEN,
            12,
        )
        box(
            8.87,
            0.46,
            2.30,
            1.10,
            tr("独立残差 R", "Residual R") + "\n" + r"$\psi([A,L])$" + "\n1×1 · 3×3 · 3×3",
            TAN,
            11,
        )
        box(12.02, 2.91, 1.76, 1.11, tr("求和 Y", "Output Y") + "\nU + E + R", GREEN, 12)
        edge((1.75, 5.67), (2.26, 5.67))
        edge((4.11, 5.67), (4.65, 5.67))
        edge((5.12, 5.25), (5.12, 3.97))
        edge((1.75, 3.33), (3.06, 3.33))
        edge((5.27, 3.58), (5.61, 3.58), (5.61, 4.13), (6.03, 4.13))
        edge((5.27, 3.00), (5.63, 3.00), (5.63, 2.48), (6.03, 2.48))
        edge((5.58, 5.67), (8.87, 5.67))
        edge((8.10, 4.13), (8.49, 4.13), (8.49, 5.22), (8.87, 5.22))
        edge((5.53, 5.25), (5.53, 4.79), (8.30, 4.79), (8.30, 3.74), (8.87, 3.74))
        edge((8.10, 2.48), (8.53, 2.48), (8.53, 3.16), (8.87, 3.16))
        edge((10.02, 4.98), (10.02, 3.97))
        edge((11.17, 5.45), (11.61, 5.45), (11.61, 1.01), (11.17, 1.01))
        edge((1.0, 2.91), (1.0, 1.01), (8.87, 1.01))
        edge((11.17, 3.47), (12.02, 3.47))
        edge((10.02, 0.46), (10.02, 0.14), (12.90, 0.14), (12.90, 2.91))
        edge((5.12, 6.09), (5.12, 6.64), (12.90, 6.64), (12.90, 4.02), color=JADE)
        ax.text(
            8.7, 6.82, tr("恒等路径 U", "Identity shortcut U"), fontsize=12, ha="center", color=JADE
        )
    stem = OUT / f"fig{number}_{'zh' if zh else 'en'}"
    fig.savefig(
        stem.with_suffix(".png"), dpi=320, facecolor="white", bbox_inches="tight", pad_inches=0.23
    )
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.23)
    plt.close(fig)


if __name__ == "__main__":
    for zh in (False,):
        for number in (1, 2):
            draw(zh, number)
