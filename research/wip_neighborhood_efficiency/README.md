# WIP 特化邻域离线验证

先读 [报告](report.md)、[定义](neighborhood_definitions.md)、[冻结规则](protocol.md)。基线 master 0fa375a3dbbc1cd9198df1563d4fa2a5ccd7676a，Python 3.9 标准库。依赖相邻目录 buffer_arbitration_stage_a 的 P1、wip_decision_controllability_stage_b/records 的原始微事件与 catalog、wip_decision_structure_stage_c 的关联逻辑和 validation_records、event_graph_audit_stage_d 的图和 candidate_recovery、shortage_supply_guidance 的原始评分、计划、cache。无正式实验调用。

复现请在仓库独立副本中仅复制本目录 py 与 md 到同名空目录，保留其他历史目录，进入本目录按序执行。build 会拒绝覆盖现有冻结结果。
 
    python3 -B protect.py before before.json
    python3 -B build.py
    python3 -B run_study.py
    python3 -B timing.py
    python3 -B metrics.py
    python3 -B mechanism.py
    python3 -B finish.py
    python3 -B protect.py after before.json

已有评价可直接从 metrics 开始复算。耗时会浮动。保护比较排除 .git 和本研究目录。candidate_sets 按父代的 source 指向 B/records，原 OS 在 fixture.OS，MS 三元组见 fixture.MS。edits 对应 OS 移出位置、插入位置（零基，邻位按历史等价方向存储），或 MS 工件、工序下标、新机。code 是完整 OS 与 ms_index_order 机器列表的紧凑 JSON SHA256。pools[k] 每条为目标、原获选者、控制工序、现场信息，容量现场依次为缓冲、微事件、时刻、原机、占用者。普通对照仅存入选编辑。完整 S2 理由在原 local_supply_estimates.json 同键。
 
frozen_selection 保存前缀，requests 保存合并请求及补诊，selected 三元组为方案、序列号、位次。jsonl 是逐父代日志，traces/<code>.gz 存新增局部诊断轨迹，历史轨迹不足处空白。evaluation_results 的 M/S 是实际目标，机制表 M/S 为父减子。预算表 group 中 OS/MS/short/comp 分别是 R-OS、R-MS、R-MS-short、R-OS-comp。groups 和 pairs 有分实例及 all 汇总，call/common/full 为全部、共同等量、双方满额。表中比率为小数，时间为秒。paired 中 a/b 对应左/右。candidate_overlap 中 shared 为交集，其他为前者独有，main_seen 为主实验任一方案实际触及。times 是重型审计路径，compact_times 为同集合轻量路径。runtime_summary 包含父代成本与各档结果。
