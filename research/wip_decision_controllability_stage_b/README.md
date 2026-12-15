# 阶段 B · P1 解码下的资源决策可控性

基线为 `master`，提交 `0fa375a3dbbc1cd9198df1563d4fa2a5ccd7676a`。直接调用阶段 A 的研究解码器及原正式 OS 插入，共用正式约束与评价。使用阶段 2A 原定 18 个父代，其 OS/MS 由阶段 A 原始结果原样复用。主样本未补充。三个附加小例子沿用阶段 A 明确案例，其结果单列。抽取按真实事件位置等距和固定排序执行，本轮未进行随机扰动。

从仓库根目录运行，Python 3.9 或更高版本：

```sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
python3 research/wip_decision_controllability_stage_b/stage_b.py --workers 4
python3 research/wip_decision_controllability_stage_b/summarize.py
```

已存在的父代记录按父代及政策跳过，因此可断点续跑。独立复现请保留交付目录原始结果，并在空的诊断副本目录中运行。

- `protocol.md` 保存事前候选生成、覆盖与归因约定。
- `decision_trace.json` 是全量压缩父代轨迹索引，指向 `records/*.json.gz`。每个子文件包含原始 OS/MS、全部派工前候选、库存与机器状态、空位记录、完整 provenance，及子代控制对照和目标变化。每个子代均保留具体编辑、重要事件差异和终局签名。
- `interventions.csv` 包含 1,109 条尝试记录，包括没有合格编辑和各方向结果。相同具体编辑可对应多个目标，实际全量仅 **831 个子代解码**。
- `controllability_summary.json` 按总体、实例、父代、区域和类别保留统计，并与机制组分开。
- `counterexamples.json` 保存命中、未命中、同态不可控以及第三候选截获容量的对照。
- `mapping_table.md`、`report.md` 汇总设计边界。 `protection.json` 保存正式代码、历史研究和输入的哈希及正式结果目录文件元数据。

### 重放一个具体子代

压缩记录的 `fixture.MS` 以 `[job, op, machine]` 保存。`attempts[].edit` 的 OS 元组为 `["OS", 旧零基索引, 删除后插入索引]`；MS 元组为 `["MS", job, op, 目标机器]`。将其传入 `stage_b.resolve(order, ms, edit)`，用 `observe.actual(fixture, policy, order, ms, all_states=True)` 重放。目标比较按父代身份、缓冲和微观派工前状态而非事件编号对齐。
