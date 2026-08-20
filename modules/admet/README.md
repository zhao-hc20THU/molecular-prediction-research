# ExpansionRx / in-house ADMET 建模

## 目标与边界

本模块将量化处理、XGBoost、特征筛选、GNN 和报告分析放在同一条可追踪工作链中。核心端点为 LogD 与 KSOL；其他 ADMET 端点用于探索性多任务建模。

原始 ExpansionRx 表和内部保留集不在仓库中。代码依赖调用方按数据契约提供输入，不应把仓库中的记录数、哈希或标签规则当作可替代的数据文件。

## 工作流

1. 规范化结构并审计重复、标签冲突和训练—验证重合。
2. 生成三维构象，计算 E3FP、SOAP、xTB 及 Gaussian 三环境量化特征。
3. 组装 RDKit、RECON6、E3FP、SOAP、QM 五类输入；Morgan 指纹作为独立二维基线。
4. 在训练折内完成缺失过滤、插补、频率筛选、SOAP PCA 和相关特征归组。
5. 以无立体 Murcko scaffold 五折划分训练 XGBoost，并用 matched shadow 与 held-out 置换重要性评估特征组。
6. 只有两个端点均满足删减条件，且删减模型通过 0.05 log-unit MAE 非劣门槛，才接受删除。
7. 在相同数据角色下训练 Chemprop D-MPNN，对比图结构、局部电荷、紧凑 QM 模块和传统描述符。
8. 汇总外层验证、TreeSHAP、精确置换重要性和 GNN 对照结果。

![数据与特征流程](figures/data_and_feature_pipeline.png)

## 代码结构

- `data_contract.py`、`snapshot.py`：数据角色和快照完整性。
- `splits.py`：无立体 Murcko scaffold 划分。
- `assembly.py`、`development.py`：特征装配与折内预处理。
- `screening.py`、`models.py`：XGBoost、matched shadow、分组置换和非劣判断。
- `chemprop_runner.py`、`training_tasks.py`：Chemprop 任务生成和运行契约。
- `frozen_route.py`、`evaluation.py`、`production_refit.py`：方案冻结、保留集评价和生产重拟合。
- `runtime.py`、`worker.py`、`monitor.py`：多 GPU 任务状态与只读监控。

`Pass1` 在代码中指每个分子的第一构象特征快照；不是数据集名称。`frozen route` 指模型方案冻结后的保留集评价路径。

图件中的缩写：`62-drop` 表示删除 62 个相关特征组后的模型；`keep-only` 表示只保留筛选状态为 keep 的探索模型；`G0` 是图结构基线；`F63` 是加入全部 14 项全分子 QM 特征的组合；`Gx` 在 F63 基础上进一步加入 xTB 重原子电荷、三环境 CM5 电荷和 Wiberg 键级。

## 安装与测试

```bash
cd modules/admet
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
```

按任务安装可选依赖：

```bash
python -m pip install -e '.[boost]'
python -m pip install -e '.[chemprop]'
```

Chemprop 依赖固定为 2.2.4，PyTorch 固定为 2.7.1；XGBoost 固定为 3.2.0。GPU、CUDA 和驱动版本应在每次实验记录中单独保存。

## 输入契约

默认配置位于 `config/default.json`。输入至少需要：

- 唯一记录标识与规范化结构标识；
- `train`、`validation` 或 `inhouse_test` 数据角色；
- LogD、KSOL 标签及其变换状态；
- 特征列到 RDKit、RECON6、E3FP、SOAP、QM 或 Morgan 的家族映射；
- 构象到分子的映射；
- 数据快照哈希。

预处理器只能在训练折拟合。公开验证集不用于特征选择或早停；内部保留集不用于任何训练决策。

## 结果入口

- [总体结果](../../docs/RESULTS.md#1-expansionrx--in-house-admet)
- [XGBoost 模型比较](figures/xgb_model_performance.png)
- [特征删减效果](figures/xgb_feature_reduction.png)
- [LogD TreeSHAP](figures/treeshap_logd.png)
- [KSOL TreeSHAP](figures/treeshap_ksol.png)
- [LogD 置换重要性](figures/permutation_importance_logd.png)
- [KSOL 置换重要性](figures/permutation_importance_ksol.png)
- [GNN 特征贡献](figures/gnn_feature_contribution.png)

## 已知限制

- 公开验证集不是骨架独立测试集。
- 早期 62 组删减掩码含旧 E3FP 空间中的 12 组，不能迁移到修正后的 1,024 位 E3FP。
- 多数 Chemprop 组合只运行一个随机种子，适合形成假设，不适合宣布稳定排名。
- 三环境量化派生特征在三个构象批次中的完成度不完全一致，装配前必须按分子和构象核对状态。
