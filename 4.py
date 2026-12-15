# -*- coding: utf-8 -*-
"""
《机器学习及应用》实验 1：数据整理与可视化 —— 任务四

完成内容：
  1. 读取与任务三同一被试（训练集 50003）的 FC 矩阵，核对形状、
     数值范围、对称性与对角线；
  2. 固定色标 [-1, 1] 绘制 200×200 热图，并解释颜色含义。

运行方式：python code/4.py
图片输出：code/figures/fc_50003_heatmap.png
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

# ----------------------------------------------------------------------------
# 0. 路径与参数（与任务三保持同一被试）
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[1] / "机器学习及应用_学生实验材料"
DATA_DIR = BASE / "01_划分好的数据集"
FIG_DIR = Path(__file__).resolve().parent / "figures"

SPLIT = "训练集"
SUBJECT = "50003"
FC_CSV = DATA_DIR / SPLIT / "FC" / f"{SUBJECT}.csv"
FEATURE_CSV = DATA_DIR / SPLIT / "完整连接特征_19900维.csv"
ROI_ID_COL = "roi_id"          # 第一列是区域行名，不是相关值
N_ROI = 200
TRIU_SIZE = N_ROI * (N_ROI - 1) // 2       # 上三角（不含对角）元素个数 = 19900


def setup_chinese_font() -> str:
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
# 1. 读取 FC 并核对形状、范围、对称性、对角线
# ----------------------------------------------------------------------------
def load_fc() -> tuple[pd.DataFrame, np.ndarray]:
    title("1. 读取 FC 矩阵")
    df = pd.read_csv(FC_CSV, encoding="utf-8-sig")
    matrix = df.drop(columns=ROI_ID_COL).to_numpy(dtype=float)

    roi_names = df[ROI_ID_COL].tolist()
    print(f"被试编号：{SUBJECT}（{SPLIT}）")
    print(f"文件：{FC_CSV.relative_to(BASE)}")
    print(f"文件形状：{df.shape}（{df.shape[0]} 行 × {df.shape[1]} 列）")
    print(f"矩阵形状：{matrix.shape}"
          f"  →  数值主体 {matrix.shape[0]}×{matrix.shape[1]}")
    print(f"第一列 {ROI_ID_COL}：{roi_names[0]} … {roi_names[-1]}（区域行名，不是相关值）")
    print(f"行名与列名顺序一致：{roi_names == list(df.columns[1:])}")
    return df, matrix


def check_fc(matrix: np.ndarray) -> dict:
    title("2. 形状 / 数值范围 / 对称性 / 对角线 核对")

    n, m = matrix.shape
    off = ~np.eye(n, dtype=bool)                     # 非对角掩码
    off_vals = matrix[off]
    diag = np.diag(matrix)
    asym = float(np.abs(matrix - matrix.T).max())    # 对称性偏差
    diag_dev = float(np.abs(diag - 1.0).max())       # 对角线偏离 1 的程度

    print(f"[形状] {n} × {m}，"
          f"{'方阵，符合 200 个脑区' if n == m == N_ROI else '异常，请检查'}")
    print(f"       上三角（不含对角）元素个数：{n * (n - 1) // 2}"
          f"（应为 {TRIU_SIZE}，即‘完整连接特征_19900维’）")

    print(f"[数值范围] 全矩阵：min = {matrix.min():.6f}，max = {matrix.max():.6f}")
    print(f"           非对角元素：min = {off_vals.min():.6f}，"
          f"max = {off_vals.max():.6f}，|r| 最大 = {np.abs(off_vals).max():.6f}")
    print(f"           是否全部落在 [-1, 1]："
          f"{bool(matrix.min() >= -1 - 1e-12 and matrix.max() <= 1 + 1e-12)}")
    print(f"           负相关占比：{(off_vals < 0).mean():.2%}"
          f"（保留负相关），正相关占比：{(off_vals > 0).mean():.2%}")

    print(f"[对称性] max|M - M.T| = {asym:.3e} → "
          f"{'严格对称（M 为对称矩阵）' if asym < 1e-12 else '不对称，请检查'}")

    print(f"[对角线] 取值：min = {diag.min():.6f}，max = {diag.max():.6f}，"
          f"max|diag - 1| = {diag_dev:.3e}")
    print(f"         对角线全部为 1："
          f"{'是（每个区域与自身完全相关）' if diag_dev < 1e-12 else '否'}")

    print(f"[缺失值] NaN 个数：{int(np.isnan(matrix).sum())}")

    # 与“完整连接特征_19900维.csv”交叉验证：应为上三角按行展开
    big = pd.read_csv(FEATURE_CSV, encoding="utf-8-sig", dtype={"被试编号": str})
    row = big.loc[big["被试编号"] == SUBJECT].drop(columns="被试编号").to_numpy(float).ravel()
    flat = matrix[np.triu_indices(n, k=1)]
    diff = float(np.abs(flat - row).max()) if row.size == flat.size else float("nan")
    print(f"[交叉验证] 本矩阵上三角展开后与“完整连接特征_19900维.csv”中 "
          f"{SUBJECT} 一行完全一致：{diff == 0.0}"
          + (f"（最大差异 {diff:.3e}）" if diff == diff and diff != 0.0 else ""))

    return {"diag": diag, "off_vals": off_vals, "asym": asym, "diag_dev": diag_dev}


def plot_heatmap(matrix: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 7.5))

    # 固定色标 [-1, 1]：红色 = 正相关，蓝色 = 负相关，白色 ≈ 0（以 0 为中心）
    im = ax.imshow(matrix, cmap="RdBu_r",
                   norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1),
                   interpolation="nearest", aspect="equal")

    ticks = [0, 49, 99, 149, 199]
    tick_labels = ["roi_001", "roi_050", "roi_100", "roi_150", "roi_200"]
    ax.set_xticks(ticks, tick_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(ticks, tick_labels, fontsize=9)
    ax.set_xlabel("脑区（列）")
    ax.set_ylabel("脑区（行）")
    ax.set_title(f"{SPLIT}被试 {SUBJECT} 的 FC 矩阵（Pearson 相关，200×200，色标固定 [-1, 1]）",
                 fontsize=12)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=[-1, -0.5, 0, 0.5, 1])
    cbar.set_label("Pearson 相关系数 r")
    cbar.ax.set_yticklabels(["-1\n完全负相关", "-0.5", "0\n无线性关系",
                             "0.5", "1\n完全正相关"], fontsize=8)

    fig.text(0.02, 0.01,
             "颜色说明：红色 = 正相关（同步活动），蓝色 = 负相关（反向活动），"
             "白色 ≈ 0（无线性关系）；\n对角线为 1（红色）表示区域与自身相关。"
             "颜色只表示相关强弱，不代表因果或纤维束连接。",
             fontsize=9, color="#333333")
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"fc_{SUBJECT}_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"热图已保存：{out}")


def main() -> None:
    font = setup_chinese_font()
    print(f"中文字体：{font}")

    df, matrix = load_fc()
    stats = check_fc(matrix)
    plot_heatmap(matrix)

    title("结论与颜色解释")
    print(f"· 形状：FC 文件 {df.shape}，数值主体为方阵 {matrix.shape}，"
          f"第一列 {ROI_ID_COL} 是区域行名；")
    print(f"· 数值范围：全矩阵 [{matrix.min():.4f}, {matrix.max():.4f}]，"
          f"非对角相关 |r| 最大 {np.abs(stats['off_vals']).max():.4f}，"
          f"都在 [-1, 1] 内，且保留负相关 {(stats['off_vals'] < 0).mean():.1%}；")
    print(f"· 对称性：max|M - M.T| = {stats['asym']:.1e}，严格对称；")
    print(f"· 对角线：全部等于 1（最大偏差 {stats['diag_dev']:.1e}）；")
    print("· 颜色：色标固定 [-1, 1] 并以 0 为中心 —— 红=正相关、蓝=负相关、"
          "白≈0；对角线呈红色。")
    print("· 本图绝大多数非对角元素接近白色（|r| 较小），"
          "说明单个被试的功能连接整体偏弱；颜色不表示因果或纤维束连接。")

    if matplotlib.get_backend().lower() not in {"agg", "pdf", "svg", "ps"}:
        plt.show()


if __name__ == "__main__":
    main()
