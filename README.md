# Molecular Property and β-Carbon Reactivity Research

本仓库面向后续研究人员，集中保存两个相互独立的科研板块。两个板块共享“小分子结构—量化表征—性质解释”的研究背景，但数据、模型、评价边界和交付物分别维护。

## 研究板块

### 1. ExpansionRx / in-house ADMET 建模

完整工作链为：

> 数据核查 → 三维构象与量化处理 → 多源特征组装 → XGBoost 训练 → 特征筛选 → Chemprop GNN 训练 → 报告与解释分析

该板块覆盖 LogD、KSOL 以及探索性的多终点 ADMET 建模。仓库包含泄漏控制的训练框架、测试、配置、关键结果说明和可复核图件。原始商业数据、内部测试分子、计算日志、模型权重和量化软件输出不在仓库中。

入口：[modules/admet/README.md](modules/admet/README.md)

### 2. 并环丙烯酰胺 β-C 反应性分析

完整工作链为：

> 结构与质子化状态定义 → 构象优化 → DFT 单点与电荷分析 → β-C Fukui 指数 → pKaH 与构象效应 → 图表和正式报告

该板块比较 A、B 两组化合物及其 E/Z、质子化状态，重点分析 β-C 局域亲电性。仓库包含最终报告、分析数据、图件和结果复核脚本。

入口：[modules/beta_c/README.md](modules/beta_c/README.md)

## 仓库结构

```text
.
├── README.md
├── Makefile
├── docs/
│   ├── HANDOFF.md
│   ├── RESULTS.md
│   └── DATA_POLICY.md
└── modules/
    ├── admet/
    │   ├── config/
    │   ├── figures/
    │   ├── results/
    │   ├── src/expansionrx_gpu/
    │   └── tests/
    └── beta_c/
        ├── data/
        ├── figures/
        ├── report/
        └── scripts/
```

## 已核实的主要结果

- ADMET 数据：7,618 条原始记录，7,617 个唯一规范化结构；正式建模记录 7,608 条，其中训练集 5,326 条、公开验证集 2,282 条。
- 三维与量化处理：生成 22,466 个合格构象；后续三环境派生特征并未在全部构象上齐备，使用时必须按实际完成状态筛选。
- XGBoost 特征筛选：删除 62 个相关组、83 列输入，组数从 491 降至 429，列数从 635 降至 552。LogD 与 KSOL 均通过预设的 0.05 log-unit MAE 非劣门槛。
- XGBoost 外层验证：LogD MAE 0.4047、R² 0.7888；KSOL MAE 0.4086、R² 0.5430。
- GNN：量化特征的增益依赖端点与特征组合；局部电荷在部分单种子实验中改善 LogD 或 KSOL，全量量化特征并未稳定优于图结构基线。
- β-C：A 组化合物 4 的平均 NPA β-C `f+` 最高（0.2986）；B 组化合物 5 和 7 较高（0.2975、0.2926）。13 个构象中 NPA 与 Hirshfeld `f+` 排序高度一致，Pearson 0.9989、Spearman 0.9890。

完整数值和适用边界见 [docs/RESULTS.md](docs/RESULTS.md)。

## 快速检查

```bash
# ADMET 框架单元测试
make test-admet

# β-C 数据一致性和关键统计复核
make check-beta-c
```

ADMET 可选依赖分为 XGBoost 与 Chemprop 两组，安装方式和数据契约见模块 README。β-C 复核脚本只使用 Python 标准库。

## 数据与许可边界

本仓库不分发 ExpansionRx 原始数据、内部测试集或第三方软件输出。代码、数据表和报告的使用范围由项目授权及其上游数据/软件许可共同决定；当前仓库未附加公共再分发许可证。详见 [docs/DATA_POLICY.md](docs/DATA_POLICY.md)。
