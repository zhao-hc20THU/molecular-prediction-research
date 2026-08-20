# 并环丙烯酰胺 β-C 反应性分析

## 研究问题

本模块比较两组并环丙烯酰胺结构的 β-C 局域亲电性，并考察 E/Z 构型、末端胺质子化、构象内氢键和全局亲电性对排序的影响。

结构编号采用报告中的直接标识：A 组为 1—4，B 组为 5—7；`-H+` 表示末端胺质子化，`E/Z` 表示烯键构型，`REF` 表示奈拉替尼参考结构。

## 方法

1. 用 ωB97X-D/def2-SVP/SMD（水）进行几何优化和频率检查。
2. 用 ωB97X-D/def2-TZVP/SMD（水）计算 NBO/NPA、电荷、轨道、偶极矩和 ESP。
3. 用 ωB97X-D/def2-SVPD/SMD（水）计算垂直 N、N+1、N−1 状态。
4. 分别由 NPA 与 Hirshfeld 电荷差分得到 β-C `f+`、`f−`。
5. 将局域 Fukui 指数与全局亲电性、键长、键级和 NBO 供受体作用并列比较。
6. 对含末端胺的结构同时记录 MolGpKa 与相对 QM pKaH。

## 文件说明

- `report/beta_c_analysis.pdf`：最终版报告。
- `data/conformer_results.csv`：构象级电子结构与 β-C 指标。
- `data/structure_summary.csv`：按报告编号汇总的结构结果。
- `data/beta_c_hirshfeld_fukui.csv`：NPA/Hirshfeld Fukui 对照。
- `data/terminal_amine_pkah.csv`：MolGpKa 结果。
- `data/terminal_amine_relative_pkah.csv`：相对 QM pKaH。
- `data/*_pearson.csv`、`data/*_spearman.csv`：A、B 组描述性相关矩阵。
- `scripts/summarize_results.py`：关键结果复核。

## 快速复核

```bash
python3 scripts/summarize_results.py --check
```

脚本重新计算结构平均 NPA β-C `f+`，并在 13 个构象上计算 NPA/Hirshfeld `f+` 的 Pearson 与 Spearman 相关。检查通过时退出码为 0。

![β-C Fukui 与 pKaH](figures/03_beta_fukui_pkah.png)

## 解释边界

- `f+` 是局域亲电性描述符，不是实验反应速率。
- NPA 与 Hirshfeld 高相关说明当前结构集合中的排序稳健，不代表所有电荷方案普遍等价。
- A、B 组相关矩阵样本量分别为 7 和 6，只作描述性比较。
- 全局亲电性与局域 β-C `f+` 回答的问题不同，排序不一致并非计算矛盾。
- 2-H+-Z 的开壳层解敏感，应同时保留收敛方案和自旋状态记录。
