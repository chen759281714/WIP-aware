# 阶段 C · WIP 资源依赖与目标相关决策依据

基于 `master` 的 `0fa375a3dbbc1cd9198df1563d4fa2a5ccd7676a`。只复用阶段 B 的 18 个 P1 主组父代，保持其原 OS/MS、物理规则、仲裁、评价和数据版本。脚本均为标准库 Python。

在仓库根目录按顺序运行：

```sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
python3 research/wip_decision_structure_stage_c/structure.py
python3 research/wip_decision_structure_stage_c/verify.py
python3 research/wip_decision_structure_stage_c/diagnostics.py
```

第一步仅以父代轨迹生成候选并封存候选和协议哈希。第二步检查哈希后方读取阶段 B 子代资料，事前固定的最早/最晚目标按同一规则抽样确认。相同父代同编码只解码一次。第三步汇总全部结构、固定窗口反事实约束和附加机制结果。复现时建议保留原结果，在独立研究副本执行，单个子代的 OS/MS 可由候选中的 edit 和阶段 B 父代直接重建。

| 文件 | 内容 |
|---|---|
| `report.md`、`protocol.md` | 中文研究结论与事前规则 |
| `critical_blocking.csv`、`capacity_opportunities.json` | 所有正时长阻塞、时松弛、FIFO 前缀及关键释放的其他可供下游 |
| `fifo_competition_analysis.csv` | 所有原赢家/落选者组合，时间、需求、松弛和干预可定位性 |
| `shortage_intervals.csv`、`shortage_dependencies.json` | 精确积分片段、缺口成因、实际或备选供给与消耗控制 |
| `decision_candidates.json`、`frozen_manifest.json` | 重放前候选全集、来源与封存哈希 |
| `mechanism_validation.csv`、`validation_records/*.json.gz` | 阶段 B 探索性记录与本轮真实子代、逐缓冲影响、完整重放证据 |
| `structure_summary.json`、`counterexamples.json` | 父代/实例/区域、覆盖率、局部与全局区别以及反例 |
| `coupling_table.md`、`graph_requirements.md` | 可行性联动和扩展图需求 |
| `protection.json` | 既有文件逐项校验、正式实验文件元数据、工作区状态 |

`mechanism_validation.csv` 的 `stage_B_exploratory` 行只作历史探索复核。新重放 `delta_M`、`delta_S` 按子代减父代，负值为改善。`local_delta` 按原时刻/面积减新值，正值为目标局部改善。Shortage 的区间和局部比较固定在原父代缺口窗口，子代全局 Shortage 仍按正式代码的新活动终点计算。
