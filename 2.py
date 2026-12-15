# -*- coding: utf-8 -*-
"""
《机器学习及应用》实验 1：数据整理与可视化 —— 任务二

完成内容：
  1. 制作“数据划分 × 类别”的计数表，并绘制柱状图；
  2. 仅针对训练集，统计年龄的最小值、最大值、均值、中位数，并绘制直方图。

运行方式：python code/2.py
图片输出：code/figures/*.png
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

# ----------------------------------------------------------------------------
# 0. 路径、常量与绘图环境
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[1] / "机器学习及应用_学生实验材料"
INFO_CSV = BASE / "02_被试说明" / "被试信息汇总.csv"
FIG_DIR = Path(__file__).resolve().parent / "figures"

SPLITS = ["训练集", "验证集", "测试集"]      # 固定顺序，便于与官方统计表对照
LABEL_NAMES = {0: "对照组（标签0）", 1: "ASD（标签1）"}
AGE_COL = "年龄（岁）"
COLOR_0, COLOR_1 = "#4C72B0", "#DD8452"      # 对照组 / ASD 配色


def setup_chinese_font() -> str:
    """选择一个可用的中文字体，避免图中中文变方框。"""
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC", "DejaVu Sans"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False   # 正常显示负号
    return plt.rcParams["font.sans-serif"][0]


def title(text: str) -> None:
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def savefig(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


# ----------------------------------------------------------------------------
# 1. “数据划分 × 类别”计数表与柱状图
# ----------------------------------------------------------------------------
def build_crosstab(info: pd.DataFrame) -> pd.DataFrame:
    """交叉计数表：行=数据划分，列=类别标签，末行/末列带合计。"""
    table = pd.crosstab(info["数据划分"], info["类别标签"],
                        margins=True, margins_name="合计")
    table = table.reindex(SPLITS + ["合计"])                 # 按固定顺序排列
    table = table[[0, 1, "合计"]]                            # 列顺序：0、1、合计
    table.columns = [LABEL_NAMES.get(c, "合计") for c in table.columns]
    table.index.name = "数据划分"
    return table


def plot_crosstab(table: pd.DataFrame) -> None:
    """分组柱状图 + 合计折线式标注。"""
    body = table.loc[SPLITS, [LABEL_NAMES[0], LABEL_NAMES[1]]]   # 不含“合计”列
    x = range(len(SPLITS))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8, 5))
    b0 = ax.bar([i - width / 2 for i in x], body[LABEL_NAMES[0]], width,
                label=LABEL_NAMES[0], color=COLOR_0)
    b1 = ax.bar([i + width / 2 for i in x], body[LABEL_NAMES[1]], width,
                label=LABEL_NAMES[1], color=COLOR_1)

    for bars in (b0, b1):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.0f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=10)
    for i, split in enumerate(SPLITS):
        top = body.loc[split].max()
        ax.annotate(f"合计 {int(body.loc[split].sum())}", (i, top + body.to_numpy().max() * 0.04),
                    ha="center", fontsize=10, color="#444444")

    ax.set_xticks(list(x))
    ax.set_xticklabels(SPLITS)
    ax.set_xlabel("数据划分")
    ax.set_ylabel("被试人数")
    ax.set_title("各数据划分的类别计数（ABIDE-CC200，共 765 人）")
    ax.set_ylim(0, body.to_numpy().max() * 1.18)
    ax.legend(title="类别")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    print(f"柱状图已保存：{savefig(fig, 'split_label_bar.png')}")


# ----------------------------------------------------------------------------
# 2. 训练集年龄统计与直方图
# ----------------------------------------------------------------------------
def age_statistics(info: pd.DataFrame) -> pd.Series:
    """只取训练集被试的年龄列做描述统计。"""
    age = info.loc[info["数据划分"] == "训练集", AGE_COL]
    return pd.Series({
        "样本数": int(age.count()),
        "最小值": age.min(),
        "最大值": age.max(),
        "均值": age.mean(),
        "中位数": age.median(),
        "标准差": age.std(),
        "缺失值": int(age.isna().sum()),
    })


def format_stats(stats: pd.Series) -> pd.Series:
    """计数类字段显示为整数，其余保留 4 位小数，便于阅读。"""
    int_keys = {"样本数", "缺失值"}
    return pd.Series(
        {k: (f"{int(v)}" if k in int_keys else f"{v:.4f}") for k, v in stats.items()},
        name="数值",
    )


def plot_age_histogram(info: pd.DataFrame, stats: pd.Series) -> None:
    age = info.loc[info["数据划分"] == "训练集", AGE_COL].dropna()
    bins = range(int(age.min()) // 5 * 5, int(age.max()) + 6, 5)   # 5 岁一档

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(age, bins=bins, color="#55A868", edgecolor="white", alpha=0.9)
    ax.axvline(stats["均值"], color="#C44E52", linestyle="--", linewidth=2,
               label=f"均值 = {stats['均值']:.2f}")
    ax.axvline(stats["中位数"], color="#8172B3", linestyle="-.", linewidth=2,
               label=f"中位数 = {stats['中位数']:.2f}")

    ax.set_xlabel("年龄（岁）")
    ax.set_ylabel("被试人数")
    ax.set_title(f"训练集年龄分布直方图（n = {int(stats['样本数'])}，组距 5 岁）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    print(f"直方图已保存：{savefig(fig, 'train_age_hist.png')}")


def main() -> None:
    plt.rcParams["font.sans-serif"] = []
    font = setup_chinese_font()
    matplotlib.rcParams["figure.max_open_warning"] = 0

    info = pd.read_csv(INFO_CSV, encoding="utf-8-sig", dtype={"被试编号": str})
    print(f"中文字体：{font}｜被试信息汇总：{info.shape[0]} 行 × {info.shape[1]} 列")

    # ---- 1. 数据划分 × 类别 ----
    title("1. “数据划分 × 类别”计数表")
    table = build_crosstab(info)
    print(table.to_string())
    print("\n行内类别比例：")
    for split in SPLITS:
        n0, n1 = table.loc[split, LABEL_NAMES[0]], table.loc[split, LABEL_NAMES[1]]
        n = n0 + n1
        print(f"  {split}：对照组 {n0}/{n} = {n0 / n:.1%}，"
              f"ASD {n1}/{n} = {n1 / n:.1%}")

    # 与官方统计表核对
    official = pd.read_csv(BASE / "02_被试说明" / "样本数量统计.csv",
                           encoding="utf-8-sig")
    official = official.set_index("数据划分").reindex(
        SPLITS + ["全部"]).rename(index={"全部": "合计"})
    official.columns = [LABEL_NAMES.get(c, c) for c in official.columns]
    match = table.equals(official)
    print(f"\n与官方 样本数量统计.csv 完全一致：{match}")
    if not match:
        print(official.to_string())

    plot_crosstab(table)

    # ---- 2. 训练集年龄统计 ----
    title("2. 训练集年龄统计")
    stats = age_statistics(info)
    print(format_stats(stats).to_string())
    gap = stats["均值"] - stats["中位数"]
    print(f"\n极差：{stats['最大值'] - stats['最小值']:.2f} 岁（"
          f"{stats['最小值']:.2f} – {stats['最大值']:.2f}）")
    print(f"均值比中位数高 {gap:.2f} 岁 → 分布右偏（少数高龄被试拉高均值），"
          f"主体集中在青少年段。")
    print("\n分组参考（训练集）：")
    age = info.loc[info["数据划分"] == "训练集", AGE_COL]
    bins = pd.cut(age, bins=[0, 12, 18, 30, 100],
                  labels=["儿童(≤12)", "青少年(13-18)", "成年(19-30)", ">30"])
    print(bins.value_counts().sort_index().to_string())

    plot_age_histogram(info, stats)

    title("结论")
    print("· 三集合均按类别分层划分，各类比例约 1:1；训练/验证/测试 = 459/153/153；")
    print(f"· 训练集年龄：{stats['最小值']:.2f} – {stats['最大值']:.2f} 岁，"
          f"均值 {stats['均值']:.2f}，中位数 {stats['中位数']:.2f}（右偏）；")
    print("· 年龄不是预测特征，仅用于理解数据分布；两个图分别对应计数表与年龄分布。")

    if matplotlib.get_backend().lower() not in {"agg", "pdf", "svg", "ps"}:
        plt.show()


if __name__ == "__main__":
    main()
