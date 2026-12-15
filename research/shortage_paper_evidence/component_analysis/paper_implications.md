# Shortage 专项核查对论文的含义

本文件补充上一轮 [论文主张与证据对应](../paper_evidence.md) 与 [目的建模建议稿](../paper_argument.md)。核心修订是把完整目标的供给风险关联与正库存成分的增量解释分开。

| 主张 | 本轮后的证据边界 | 建议写入论文 |
|---|---|---|
| Shortage 提供工期之外的评价信息 | 未筛选固定调度支持。完整面积和加权零库存面积给出的非支配成员在部分实例不同 | 正文保留非冗余性结果与实际工艺背景 |
| 面积形式累积缺口程度和时间 | 事件及正式评价器逐缓冲一致。零库存的边际惩罚为参考位，正库存低位的边际面积为参考位与库存差 | 正文给分解公式及共同活动时窗，附录给恒等式验证 |
| 完整 Shortage 与供给等待有关 | 未筛选组首次开工后等待的实例平均秩相关为 0.856，主要关联来自加权空库成分，该成分为 0.906 | 可称低库存暴露及与供给等待关联的风险代理。须指出这一关系主要由真实空库状态解释 |
| 正库存缺口可独立预警待料 | 贡献均值 24.27%，但偏秩相关没有稳定正向增量，改变的近工期偏好更常与等待相反 | 定位为参考线以下正库存状态在评价中的权重。突出排序权衡，避免额外预警能力和等待减少的主张 |
| 1/3 是工业临界点或最优库存低位 | 无现场定标证据。取整后阈值为 1 时正库存成分退化为零。正库存项的作用在较大缓冲配置更强 | 写为容量相关统一约定，报告已冻结近邻阈值的敏感性 |
| 优化完整目标可改善取件与效率 | 同一调度池的比较揭示评价冲突。缺少单独改变供给或取件时间的干预，也缺少现场产量、停机与库存补给条件 | 区分优化目标改善与生产结果改善。全部现有算法结果仍可用同一模型解释 |

推荐正文主线为有限缓冲的供给与消耗耦合、工期不能确定库存轨迹、按参考位度量低库存暴露、未筛选对照支持额外数值信息及模型内等待关联，然后用分解结果界定等待解释。正文可用一张组成及偏秩关联图、一张近工期逆序方向图，并在同段给出 2,436 对和 964 对的方向统计。把完整分层、残差诊断、留一敏感性、全部配对平局、Pareto 成员及事件轨迹放在补充材料。

可用正文表述：

> WIP Shortage 以工件数与时间的乘积累计中间缓冲低于容量相关参考位的暴露。未筛选调度中，该面积与模型内可识别的供给受限等待普遍同向，关联主要来自按参考位加权的零库存成分。正库存低位部分仍然影响调度评价，但控制加权空库暴露、工期及活动窗后，未展示稳定的额外正向等待关联。它在一部分近工期调度中改变偏好，而这一变化更常与等待方向不一致。因此，容量三分之一应被理解为统一的建模参考水平。

> WIP Shortage measures the time-integrated deficit below a capacity-based reference level. In the unselected schedules, the association with model-identified supply-limited waiting was stronger for the threshold-weighted empty-buffer component than for the full index. The positive-stock deficit changed preferences for some schedules with similar makespans, without showing a consistent positive incremental association with waiting. We therefore use one third of buffer capacity as a fixed modeling convention.

本轮结果没有提出必须立即更换目标的证据。保留模型的前提是论文评价对象明确为低库存暴露。若预期论文以降低实际待料为核心应用主张，则逆序与可识别性是仍然关键的问题，需要另行验证。没有证据支持把本文的事后解释归为原始设计时已有的依据。
