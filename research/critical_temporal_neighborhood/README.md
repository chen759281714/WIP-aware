# 复现与查证

在完整项目的独立副本中，保留相邻历史目录，将本研究目录初始化为仅有本目录 py 和 md 文件的空结果目录。使用 Python 3.9 标准库，进入该目录按顺序执行。不要覆盖当前冻结记录。

    python3 -B protect.py before before.json
    python3 -B freeze_plan.py
    python3 -B verify.py
    python3 -B replay.py
    python3 -B analyze.py
    python3 -B extra.py
    python3 -B finish.py
    python3 -B protect.py after before.json

已有结果可从 analyze 重算统计。时间会浮动。输入为 wip_decision_controllability_stage_b/records 的 P1 fixture、微事件和 catalog，buffer_arbitration_stage_a 的 PolicyScheduler，wip_decision_structure_stage_c 的 validation_records，event_graph_audit_stage_d 的 StateView 与 audit_graph，shortage_supply_guidance 的缓存与编码方法，wip_neighborhood_efficiency 的冻结集、计划、日志、计时及 advance。正式算法未运行。

candidate_sets 按父代记录 source、G1节点和关键弧。键 OS/MS 中 edits 对应原 fixture 上的单步编辑。邻位 OS 前移等价存为相邻反向插入，位置从零起；MS 为工件、工序下标、新机。code 为完整 OS 及 ms_index_order 的机器序列紧凑 JSON 的 SHA256。sources 记录 R 内全部具体来源，A/B 非空即属于对应关键类别。OS 的 dispatch 为获选者 Start，B 为机器弧两端。MS 的 delta 为新减旧工时，ready 为入库事件编号乘二或初始 −1，site 依次为时间、检查点、空闲段起始释放标记。偶数 2i 表示事件 i 开工前，奇数 2i+1 表示本时刻最后事件 i 后，−1 表示初始。resource 完整保存旧容量来源，详见上一轮 README。unblocking 按关键解除弧列目标、触发者、重叠与实际成功编码。

frozen_selection 定义每条序列。tasks 和各父代 jsonl 记录评价，selected 的三元组为方案、从1开始的序列号及位置。空 selected 只参加历史覆盖。evaluation_results 的 M/S 为子代目标，gain 为父减子。overlap_summary 为 candidate_overlap 汇总，history、combined、main 分别指已有历史、历史和本轮并合、八方案主预算触及的样本。details 另列前轮 W 实际抽中及非关键机会。budget_comparison、paired_comparison 为逐父代结果，groups 和 pairs 分实例及总体。两个字母配对左减右，a/b 按左右，call/common/full 分别为全调用、等实际FE、满额。时间单位秒，比例为小数。保护排除 .git 与本目录。
