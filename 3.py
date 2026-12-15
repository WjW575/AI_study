# -*- coding: utf-8 -*-
"""
《机器学习及应用》实验 1：数据整理与可视化 —— 任务三

完成内容：
  1. 固定选择训练集被试 50003，读取其 BOLD 信号文件，记录数据形状；
  2. 选取 roi_001、roi_100、roi_200 三个脑区，绘制三个折线子图；
  3. 直接使用 CSV 原始数值绘图（不平滑、不滤波、不归一化），
     横轴为时间点序号，三个纵轴各自独立。

运行方式：python code/3.py
图片输出：code/figures/bold_50003_rois.png
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

# ----------------------------------------------------------------------------
# 0. 路径与参数（被试固定为训练集的 50003）
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[1] / "机器学习及应用_学生实验材料"
DATA_DIR = BASE / "01_划分好的数据集"
INFO_CSV = BASE / "02_被试说明" / "被试信息汇总.csv"
FIG_DIR = Path(__file__).resolve().parent / "figures"

SPLIT = "训练集"
SUBJECT = "50003"
BOLD_CSV = DATA_DIR / SPLIT / "BOLD" / f"{SUBJECT}.csv"
ROIS = ["roi_001", "roi_100", "roi_200"]      # 首、中、末三个脑区
TIME_COL = "time_index"                        # 时间索引列，不是区域信号
EXPECTED_TIME_POINTS = 196                     # 见 03_数据类型示意图/图片说明.md


def setup_chinese_font() -> str:
    """选择一个可用的中文字体，避免图中中文变方框。"""
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Microsoft YaHei", "SimHei", "SimSun", "Noto Sans CJK SC", "DejaVu Sans"]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt.rcParams["font.sans-serif"][0]


def title(text: str) -> None:
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


# ----------------------------------------------------------------------------
# 1. 读取 BOLD 并记录形状
# ----------------------------------------------------------------------------
def load_bold() -> pd.DataFrame:
    title("1. 读取 BOLD 信号")
    bold = pd.read_csv(BOLD_CSV, encoding="utf-8-sig")

    n_time, n_col = bold.shape
    signal_cols = [c for c in bold.columns if c != TIME_COL]

    print(f"被试编号：{SUBJECT}（{SPLIT}）")
    print(f"文件：{BOLD_CSV.relative_to(BASE)}")
    print(f"数据形状：{bold.shape}  →  {n_time} 个时间点 × {n_col} 列")
    print(f"列构成：1 列 {TIME_COL}（索引，不是区域信号） + {len(signal_cols)} 个脑区"
          f"（{signal_cols[0]} … {signal_cols[-1]}）")
    print(f"区域信号形状：({n_time}, {len(signal_cols)})")
    print(f"时间点序号范围：{bold[TIME_COL].min()} – {bold[TIME_COL].max()}"
          f"（连续递增：{bold[TIME_COL].is_monotonic_increasing}）")
    print(f"与图片说明一致（{EXPECTED_TIME_POINTS} 个时间点）："
          f"{n_time == EXPECTED_TIME_POINTS}")
    print(f"缺失值合计：{int(bold.isna().sum().sum())}")

    # 被试背景（仅用于说明数据来源，不参与绘图）
    info = pd.read_csv(INFO_CSV, encoding="utf-8-sig", dtype={"被试编号": str})
    row = info.loc[info["被试编号"] == SUBJECT]
    if len(row):
        r = row.iloc[0]
        print(f"被试信息：{r['样本类别']}｜{r['年龄（岁）']} 岁｜{r['性别']}｜"
              f"站点 {r['采集站点']}｜划分 {r['数据划分']}")
    return bold


# ----------------------------------------------------------------------------
# 2. 三个脑区的折线子图
# ----------------------------------------------------------------------------
def describe_rois(bold: pd.DataFrame) -> pd.DataFrame:
    title("2. 所选脑区的原始数值描述")
    stats = bold[ROIS].describe().T[["min", "max", "mean", "std"]]
    stats.insert(0, "时间点数", bold[TIME_COL].count())
    print(stats.to_string())
    for roi in ROIS:
        head = "，".join(f"{v:.4f}" for v in bold[roi].head(5))
        print(f"  {roi} 前 5 个原始值：{head}")
    print("\n注：以上均为 CSV 中的原始数值，未做平滑、滤波或归一化。"
          "三个脑区均值都约等于 0（上游预处理已中心化），波动范围约 ±180。")
    return stats


def plot_rois(bold: pd.DataFrame, stats: pd.DataFrame) -> None:
    t = bold[TIME_COL].to_numpy()
    fig, axes = plt.subplots(len(ROIS), 1, figsize=(10, 8), sharex=True)
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    def fmt_mean(v: float) -> str:
        """均值接近 0 时统一写成 ≈0.00，避免出现 -0.00。"""
        return f"{v:.2f}" if abs(v) >= 5e-3 else "≈0.00"

    for ax, roi, color in zip(axes, ROIS, colors):
        signal = bold[roi].to_numpy()          # 直接使用原始 CSV 数值
        ax.plot(t, signal, color=color, linewidth=1.0)
        ax.set_ylabel(f"{roi}\n信号值")
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
        ax.set_title(
            f"{roi}：{len(signal)} 个时间点，"
            f"最小 {stats.loc[roi, 'min']:.2f}，最大 {stats.loc[roi, 'max']:.2f}，"
            f"均值 {fmt_mean(stats.loc[roi, 'mean'])}（纵轴独立）",
            fontsize=10, loc="left")

    axes[-1].set_xlabel("时间点序号（未转换为秒）")
    fig.suptitle(f"{SPLIT}被试 {SUBJECT} 的 BOLD 信号折线图（ROI 001 / 100 / 200）",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"bold_{SUBJECT}_rois.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"折线图已保存：{out}")


def main() -> None:
    font = setup_chinese_font()
    print(f"中文字体：{font}")

    bold = load_bold()
    stats = describe_rois(bold)
    plot_rois(bold, stats)

    title("结论")
    print(f"· 被试 {SUBJECT} 的 BOLD 形状为 {bold.shape}，即 "
          f"{bold.shape[0]} 个时间点 × （1 列 {TIME_COL} + 200 个脑区）；")
    print("· 已选取 roi_001、roi_100、roi_200 绘制三个折线子图，"
          "共用时间点序号横轴，三个纵轴各自独立；")
    print("· 绘图数值直接取自 CSV，未做平滑、滤波或归一化。")

    if matplotlib.get_backend().lower() not in {"agg", "pdf", "svg", "ps"}:
        plt.show()


if __name__ == "__main__":
    main()
