# 三事件图版本与调用关系

工作区基线为 master、0fa375a3dbbc1cd9198df1563d4fa2a5ccd7676a。已有工作区变化见 [保护记录](protection.json)。

| 版本 | 实际调用及数据 | 关键性入口 |
|---|---|---|
| 正式 full | [注册表](../../experiments/run_formal_comparison.py#L69) 将 full 映射到 WIPGraphDualPopulation 和 HLNS_FULL；[正式分派](../../experiments/run_formal_comparison.py#L380) 按注册表构造类。当前新跑列表为四个外部算法，full 仍可选择并进入分析。正式 [评价](../../src/algorithms/wip_graph_dual_population.py#L390) 从 StageBufferWIPScheduler 获取 provenance。 | [makespan_actions](../../src/algorithms/wip_graph_dual_population.py#L679) 从所有 R=M 回溯全部已记录弧。深度按依赖跳数计算。正式释放扫描在 [decoder.py](../../src/solution/decoder.py#L694)。 |
| 阶段 2A | [graph_data](../mgs_neighborhood_stage2a/run.py#L166) 在正式父代 provenance 上赋权、校验弧余量，再建紧入弧索引。 | G0 用正式祖先口径。G1 在紧弧上调用同一回溯函数。 |
| 阶段 2B-OS | [diagnose_os.py](../mgs_neighborhood_stage2b_os/diagnose_os.py#L99) 复用 2A 的 graph_data，另记录实际派工就绪条件。 | 从 G0 中区分 G1 内外，用同样的单次 OS 操作。 |
| 阶段 2C | [run_stage2c.py](../mgs_neighborhood_stage2c/run_stage2c.py#L100) 交叉核对紧机序及 machine 弧。 | 已就绪的紧机序分成 K 严格关键、L G0 的非严格祖先、O 其余紧关系。补充父代独立保存。 |
| 阶段 A/B 的 P1 | [policy_decoder.py](../buffer_arbitration_stage_a/policy_decoder.py#L9) 只调整已阻塞工序同缓冲且空位不足时的扫描排序。正式函数体执行入库、释放、建弧。[Observer](../wip_decision_controllability_stage_b/observe.py#L25) 记录派工前真实现场。 | 正式建图机制保持，P1 改变部分实际调度和触发边。 |
| 阶段 C、D | 阶段 C 在 18 个 B/P1 父图上做加权时间重构及固定图松弛。[C 的实现](../wip_decision_structure_stage_c/structure.py#L132) | D 基线是 P1 轨迹、正式 S/C/R 和五类弧、C 的赋权与所有终点 G1。 |

[记录器](../../src/solution/decoder.py#L22) 分开存放工序事件、活动依赖和库存事件。节点时间、ID、工件、工序和机器属于 V0。独立库存事件表留给 V1/V2。现有 [操作优先级测试](../../tests/test_encoder_decoder_operation_priority.py) 与 [图机制测试](../../tests/test_wip_graph_dual_population.py) 用作源码交叉核对。

对照 A/B/C 保护清单，当前正式 decoder、encoder 与 WIPGraphDualPopulation 的 SHA-256 均匹配。B 和 C 清单中的 P1 适配器哈希也匹配。阶段 C 冻结清单的协议、参照候选与 18 份 B/P1 压缩档案哈希逐项通过。
