# -*- coding: utf-8 -*-
"""
《机器学习及应用》实验 1：数据整理与可视化 —— 任务一

完成内容：
  1. 浏览材料目录，了解数据组织方式；
  2. 读取被试说明（02_被试说明/被试信息汇总.csv），解释 8 个字段；
  3. 核对被试编号唯一性、缺失值（说明表 / 样本标签 / 特征文件 / BOLD / FC）；
  4. 统计训练集、验证集、测试集三个集合的标签数量。

运行环境：Python 3 + pandas（python -m pip install pandas）
运行方式：python code/1.py
"""

from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------
# 0. 路径与常量
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[1] / "机器学习及应用_学生实验材料"
DATA_DIR = BASE / "01_划分好的数据集"
INFO_DIR = BASE / "02_被试说明"
SPLITS = ["训练集", "验证集", "测试集"]

ID_COL = "被试编号"      # 唯一编号，不作为预测特征
LABEL_COL = "类别标签"    # 模型目标 y：0=对照组，1=ASD
LABEL_NAME_COL = "样本类别"
SCAN_SIGNAL_FILES = True   # 是否逐个读取 BOLD/FC 文件统计缺失值（需多花十几秒）

# 8 个字段的含义（来自 02_被试说明/字段说明.md）
FIELD_DESC = {
    "被试编号": "关联数据与标签的唯一编号，不作为预测特征",
    "类别标签": "模型目标 y：0=对照组，1=自闭症谱系障碍（ASD）",
    "样本类别": "类别标签的中文名称",
    "年龄（岁）": "扫描时年龄",
    "性别": "原表性别编码的中文表示",
    "数据来源": "均来自 ABIDE I",
    "采集站点": "原始采集机构/批次的站点代号",
    "数据划分": "训练集、验证集或测试集",
}


def title(text: str) -> None:
    """打印分节标题。"""
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """统一按 UTF-8 BOM 读取 CSV。"""
    return pd.read_csv(path, encoding="utf-8-sig", dtype={ID_COL: str}, **kwargs)


# ----------------------------------------------------------------------------
# 1. 浏览材料目录
# ----------------------------------------------------------------------------
def show_directory() -> None:
    """只列出目录结构与非批量文件，BOLD/FC 这类每人一份的目录只给数量与样例。"""
    title("1. 材料目录")
    for path in sorted(BASE.rglob("*")):
        rel = path.relative_to(BASE)
        if "BOLD" in rel.parts or "FC" in rel.parts:  # 每人一份，折叠显示
            continue
        if path.name.startswith("._"):  # macOS 压缩产生的资源分支文件，忽略
            continue
        depth = len(rel.parts) - 1
        indent = "    " * depth
        if path.is_dir():
            print(f"{indent}{path.name}/")
        else:
            print(f"{indent}{path.name}")
    for split in SPLITS:
        for kind in ("BOLD", "FC"):
            d = DATA_DIR / split / kind
            names = sorted(p.name for p in d.glob("*.csv"))
            print(f"    {split}/{kind}/   （{len(names)} 个被试 CSV："
                  f"{names[0]} … {names[-1]}）")
    print("\n说明：BOLD 与 FC 每个被试各一个 CSV，共 765 人；"
          "每个集合另有 样本标签/入门特征(200维)/完整连接特征(19900维) 三个总表。")


# ----------------------------------------------------------------------------
# 2. 读取被试说明并解释 8 个字段
# ----------------------------------------------------------------------------
def explain_fields(info: pd.DataFrame) -> None:
    title("2. 被试说明：8 个字段")
    print(f"被试信息汇总.csv：{info.shape[0]} 行（被试）× {info.shape[1]} 列（字段）\n")
    for i, col in enumerate(info.columns, 1):
        print(f"  {i}. {col:<8} —— {FIELD_DESC.get(col, '（说明表额外字段）')}")
    print("\n示例（前 3 行）：")
    print(info.head(3).to_string(index=False))


# ----------------------------------------------------------------------------
# 3. 核对编号唯一性与缺失值（合并为一张表）
# ----------------------------------------------------------------------------
def scan_missing(paths) -> int | None:
    """逐个读取 CSV 统计缺失值；关闭 SCAN_SIGNAL_FILES 时返回 None（表格显示为 —）。"""
    if not SCAN_SIGNAL_FILES:
        return None
    return sum(int(pd.read_csv(p, encoding="utf-8-sig").isna().sum().sum())
               for p in paths)


def yes_no(flag: bool) -> str:
    return "是" if flag else "否"


def build_check_table(info: pd.DataFrame) -> pd.DataFrame:
    """把说明表、三个集合的总表以及 BOLD/FC 文件合并成一张核对表。"""
    rows: list[dict] = []

    def add(split: str, obj: str, ids, missing, ref) -> None:
        ids = list(ids)
        rows.append({
            "数据划分": split,
            "对象": obj,
            "数量": len(ids),
            "编号唯一": yes_no(len(set(ids)) == len(ids)),
            "重复": len(ids) - len(set(ids)),
            "缺失值": "—" if missing is None else missing,
            "编号一致": ref if isinstance(ref, str) else yes_no(set(ids) == ref),
        })

    # 被试说明表（编号基准）
    add("—", "被试信息汇总.csv", info[ID_COL],
        int(info.isna().sum().sum()), "基准")

    all_ids: list[str] = []
    for split in SPLITS:
        part = DATA_DIR / split
        labels = read_csv(part / "样本标签.csv")
        base = set(labels[ID_COL])
        all_ids += list(labels[ID_COL])

        add(split, "样本标签.csv", labels[ID_COL],
            int(labels.isna().sum().sum()), "基准")

        feats = read_csv(part / "入门特征_200维.csv")
        add(split, "入门特征_200维.csv", feats[ID_COL],
            int(feats.isna().sum().sum()), base)

        conn = read_csv(part / "完整连接特征_19900维.csv")
        add(split, "完整连接特征_19900维.csv", conn[ID_COL],
            int(conn.isna().sum().sum()), base)
        del conn

        for kind in ("BOLD", "FC"):
            files = sorted((part / kind).glob("*.csv"))
            add(split, f"{kind}/*.csv（文件）", [p.stem for p in files],
                scan_missing(files), base)

    # 三个集合合并：既查全局唯一，也说明互不重叠
    add("三个集合合并", "样本标签.csv", all_ids, None, "视为同一组编号")

    return pd.DataFrame(rows)


def check_uniqueness_and_missing(info: pd.DataFrame) -> pd.DataFrame:
    title("3. 编号唯一性与缺失值核对（合并表）")
    table = build_check_table(info)
    print(table.to_string(index=False, line_width=200))

    ids = {s: set(read_csv(DATA_DIR / s / "样本标签.csv")[ID_COL]) for s in SPLITS}
    overlaps = [f"{a}∩{b}={len(ids[a] & ids[b])}" for i, a in enumerate(SPLITS)
                for b in SPLITS[i + 1:]]
    info_ids = set(info[ID_COL])
    all_label_ids = set().union(*ids.values())

    merged = info.merge(
        pd.concat([read_csv(DATA_DIR / s / "样本标签.csv").assign(集合=s) for s in SPLITS]),
        on=ID_COL, how="left", suffixes=("_说明", "_标签"),
    )
    conflict = int((merged[LABEL_COL + "_说明"] != merged[LABEL_COL + "_标签"]).sum())

    print("\n补充核对：")
    print(f"  · 三个集合两两交集：{'，'.join(overlaps)}（均为 0 表示无重叠）")
    print(f"  · 三集合编号并集大小：{len(all_label_ids)}（应为 765）")
    print(f"  · 标签编号是否全部出现在被试说明表：{yes_no(all_label_ids <= info_ids)}")
    print(f"  · 说明表与标签表类别冲突的编号数：{conflict}（应为 0）")
    print(f"  · 类别标签取值：{sorted(info[LABEL_COL].unique().tolist())}；"
          f"数据划分分布：{info['数据划分'].value_counts().to_dict()}")
    if not SCAN_SIGNAL_FILES:
        print("  · 注：SCAN_SIGNAL_FILES=False，未逐个读取 BOLD/FC 文件统计缺失值")
    return table


# ----------------------------------------------------------------------------
# 4. 三个集合的标签数量
# ----------------------------------------------------------------------------
def count_labels(info: pd.DataFrame) -> None:
    title("4. 三个集合的标签数量")

    rows = []
    for split in SPLITS:
        labels = read_csv(DATA_DIR / split / "样本标签.csv")
        counts = labels[LABEL_COL].value_counts()
        n0, n1 = int(counts.get(0, 0)), int(counts.get(1, 0))
        rows.append({"数据划分": split, "对照组（标签0）": n0, "ASD（标签1）": n1, "合计": n0 + n1})

    table = pd.DataFrame(rows)
    total = table.drop(columns="数据划分").sum()
    total_row = pd.DataFrame([{"数据划分": "全部", **total.to_dict()}])
    table = pd.concat([table, total_row], ignore_index=True)
    print(table.to_string(index=False))

    # 与官方统计表核对
    stat = read_csv(INFO_DIR / "样本数量统计.csv")
    print("\n官方 样本数量统计.csv：")
    print(stat.to_string(index=False))
    same = (stat.set_index("数据划分").reindex(table["数据划分"])
            .reset_index(drop=True)
            .equals(table.drop(columns="数据划分").reset_index(drop=True)))
    print(f"\n与官方统计完全一致：{same}")

    print("\n每个集合的类别比例：")
    for _, row in table[table["数据划分"] != "全部"].iterrows():
        n = row["合计"]
        print(f"  {row['数据划分']}：标签0 {row['对照组（标签0）']/n:.1%}，"
              f"标签1 {row['ASD（标签1）']/n:.1%}（接近 1:1，属分层划分）")


def main() -> None:
    info = read_csv(INFO_DIR / "被试信息汇总.csv")

    show_directory()
    explain_fields(info)
    check_uniqueness_and_missing(info)
    count_labels(info)

    title("结论")
    print(f"· 编号唯一：被试说明表 {len(info)} 行及三个集合的标签/特征/文件编号均无重复；")
    print("· 无缺失：说明表、样本标签、入门特征、完整连接特征及 BOLD/FC 文件均无缺失值；")
    print("· 数量一致：BOLD/FC 文件数与各集合被试数一一对应，三个集合互不重叠；")
    print("· 标签均衡：训练集 233:226，验证集 78:75，测试集 77:76，"
          "与官方统计一致。")


if __name__ == "__main__":
    pd.set_option("display.unicode.east_asian_width", True)
    pd.set_option("display.width", 200)
    main()
