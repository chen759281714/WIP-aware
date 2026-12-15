# 阶段 D　三事件图表示能力审计

审计版本为 master、0fa375a3dbbc1cd9198df1563d4fa2a5ccd7676a。样本固定为阶段 2A 的 6 个正式实例及 18 个冻结编码在 P1 下的父代。阶段 B 从阶段 A 取得相同输入，实际派工及容量轨迹以 B 的逐父代压缩档案为准。阶段 C 的冻结清单决定Ⅲ、Ⅳ的既定参照规则。阶段 2B 的目录名为 mgs_neighborhood_stage2b_os。

| 文件 | 用途 |
|---|---|
| [report.md](report.md) | 中文结论、覆盖统计、确定性见证、改动建议 |
| [protocol.md](protocol.md) | 参照及 V0/V1/V2 输入和计数协议 |
| [graph_version_audit.md](graph_version_audit.md) | 正式图、G0/G1 与 P1 的实际调用关系 |
| [node_arc_audit.md](node_arc_audit.md) | 表 1，节点、弧和关键性 |
| [tightness_criticality_audit.md](tightness_criticality_audit.md) | 弧松弛、完整机序及关键依赖比较 |
| [neighborhood_requirements.md](neighborhood_requirements.md) | 表 2，八项具体操作及必要信息 |
| [graph_requirements.md](graph_requirements.md) | 表 3，最小图及索引完善要求 |
| [candidate_reference.json](candidate_reference.json) | 父代、完整 OS/MS、参照现象与关联、候选编码哈希 |
| [candidate_recovery.csv](candidate_recovery.csv) | 三种视图逐条对照，匹配、额外或判定理由 |
| [representation_summary.json](representation_summary.json) | 分父代及总体候选和图覆盖、G0/G1 归属 |
| [counterexamples.json](counterexamples.json) | 机制见证和原始重放记录 |
| [verification.json](verification.json) | 交付计数、阶段 2 原始档案核验及无解码并列终点检查 |
| [protection.json](protection.json) | 工作区原始文件的 SHA-256 比对与源码/数据保护 |

## 复现

在仓库根目录用项目 Python 环境启动。只重建本目录中的诊断产物，不解码父代或子代。-B 避免在依赖目录产生 Python 缓存。参照的 OS 编辑以 `["OS", 原下标, 新下标]` 表示从父代列表取出后插入；MS 编辑以 `["MS", 工件, 工序号, 新机器]` 表示。OS/MS 均可从父代重建。

~~~sh
PYTHONHASHSEED=0 python3 -B research/event_graph_audit_stage_d/audit.py
python3 -B research/event_graph_audit_stage_d/verify_outputs.py
~~~

如要在新复现前后留存保护记录，将临时文件放在项目外。保护记录包含已有工作区状态及内容哈希。

~~~sh
snapshot=$(mktemp /tmp/wip-stage-d-protection.XXXXXX)
python3 -B research/event_graph_audit_stage_d/protect.py before "$snapshot"
PYTHONHASHSEED=0 python3 -B research/event_graph_audit_stage_d/audit.py
python3 -B research/event_graph_audit_stage_d/verify_outputs.py
python3 -B research/event_graph_audit_stage_d/protect.py after "$snapshot"
~~~
