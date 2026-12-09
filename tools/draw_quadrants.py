"""Regenerate docs/quadrants.png with Matplotlib and a Chinese-capable font."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patches


ROOT = Path(__file__).resolve().parents[1]
PAPER, INK, MUTED, TEAL = "#FAF9F5", "#192F33", "#425D60", "#086D61"
GRID = "#A5B5AE"


def cjk_font(path, weight):
    if path:
        return font_manager.FontProperties(fname=str(path))
    for family in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei",
                   "PingFang SC", "WenQuanYi Zen Hei"):
        prop = font_manager.FontProperties(family=family, weight=weight)
        try:
            font_path = font_manager.findfont(prop, fallback_to_default=False)
        except ValueError:
            continue
        return font_manager.FontProperties(fname=font_path)
    raise SystemExit("找不到中文字体。请安装 Noto Sans CJK，或传入 --font 字体路径。")


def render(output, font=None):
    regular, bold = (cjk_font(font, weight) for weight in ("normal", "bold"))
    fig = plt.figure(figsize=(9, 6.7), dpi=136, facecolor=PAPER)

    def text(x, y, value, size, *, color=INK, heavy=False, **kwargs):
        return fig.text(
            x, y, value, fontsize=size, fontproperties=bold if heavy else regular,
            color=color, va="center", **kwargs,
        )

    text(.069, .94, "新手求助纯度，值得放进哪里？", 24, heavy=True)
    text(.071, .879, "四象限研究假设图   /   各指标的位置均待样本外验证", 12, color=MUTED)

    # Category labels live in axes fractions. No observation is plotted and the
    # purely illustrative internal log extent must never appear as measured data.
    ax = fig.add_axes((.117, .22, .815, .553), facecolor="none")
    ax.set_xscale("log")
    ax.set_xlim(1, 100)
    ax.set_ylim(-1, 1)
    ax.axis("off")
    ax.add_patch(patches.Rectangle((0, .5), .5, .5, transform=ax.transAxes,
                                   facecolor="#E2F1E9", edgecolor="none"))
    ax.add_patch(patches.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                   fill=False, edgecolor=GRID, linewidth=.7))
    ax.axhline(0, lw=1.1, color="#5A706A")
    ax.axvline(10, lw=.9, color=GRID)

    def quadrant(x, y, label, example, note, featured=False):
        style = dict(transform=ax.transAxes, va="center", ha="left")
        ax.text(x, y, label, fontsize=12, fontproperties=bold,
                color=TEAL if featured else MUTED, **style)
        ax.text(x, y-.138, example, fontsize=16 if featured else 15,
                fontproperties=bold, color=TEAL if featured else INK, **style)
        ax.text(x, y-.26, note, fontsize=11.4, fontproperties=regular,
                color=MUTED, **style)

    quadrant(.042, .897, "秘密武器候选", "去偏后的新手求助纯度",
             "独立样本池里的入门求助占比", featured=True)
    quadrant(.55, .897, "普及且有效？", "全民开户潮", "新增开户数的异常增长")
    quadrant(.042, .398, "冷门且低效？", "裙摆指数", "用时尚潮流推测市场周期")
    quadrant(.55, .398, "热门却易失效？", "热搜即清仓", "刷屏当日卖出全部持仓")

    text(.117, .809, "纵轴   相对宽基持有的净收益", 12, heavy=True)
    text(.085, .686, "较高", 10.5, ha="right", color=MUTED)
    text(.099, .496, "持平", 10.5, ha="right", color=INK)
    text(.085, .30, "较低", 10.5, ha="right", color=MUTED)
    text(.117, .181, "少有人跟踪", 11.5, color=MUTED)
    text(.932, .181, "广泛跟踪", 11.5, ha="right", color=MUTED)
    text(.525, .181, "横轴   跟踪普及率（拟用对数刻度）", 11.5, ha="center", heavy=True)
    fig.add_artist(plt.Line2D([.069, .932], [.129, .129], transform=fig.transFigure,
                              color=GRID, linewidth=.7))
    text(.069, .093, "判定标准", 11.5, heavy=True, color=TEAL)
    text(.194, .093, "纵轴需计入交易成本，以及减仓后错过的上涨。", 11.5, color=MUTED)
    text(.194, .051, "先检验求助升温后 20 个交易日的收益差，再检验可执行策略。", 10.7, color=MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, facecolor=PAPER, metadata={"Title": "新手求助纯度的四象限研究假设"})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "quadrants.png")
    parser.add_argument("--font", type=Path, help="path to a Chinese-capable font")
    args = parser.parse_args()
    render(args.output, args.font)
