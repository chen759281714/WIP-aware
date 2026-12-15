# WIP-aware HFSP 异构双种群模因算法 V1.0 实现与验收

2026-12-15，master，HEAD `0fa375a3dbbc1cd9198df1563d4fa2a5ccd7676a`，Python 3.9.6。依据桌面文件 `WIP_HFSP_Algorithm_Design_v1.0_20261215.md` 全文及本次任务的最新删除指令。

## 1. 结论与范围

新版独立身份为 `WIP_DUAL_POPULATION_MEMETIC_V1.0`，使用 P1。T01–T32 全部通过，18 个历史父代的中间事件和候选逐项相等。人工实例和六个正式基准实例各跑两个短种子，14/14 正常，合计 1,302 逻辑 FE、1,302 次实际完整解码，零缓存命中、零失败。该合计仅指最终版试运行批次，不含单元测试、父代回归和开发中重复检查。可以据此进入参数设置和正式接口统一工作。目前没有正式参数，也没有与其他算法的性能排名。

## 2. 变更与代码定位

- 新增 [算法唯一源码](../../src/algorithms/wip_dual_population_memetic.py)。仅依赖标准库、公共编解码及 comparison_common 的支配和分层函数。运行时无需 research、基线或历史记录。
- 新增 [T01–T32](../../tests/test_wip_dual_population_memetic.py) 和 [公共解码器测试](../../tests/test_decoder_provenance.py)。后者从原混合测试中提取，保留不依赖旧算法的四项验证。
- 修改 [正式入口](../../experiments/run_formal_comparison.py)。运行注册表仅有 nsga2、moead、spea2、mpmoga。旧身份和删除前 SHA-256 独立保留为历史读取元数据，旧默认值 N=10、N_A=2N、p_mut=.35、rho=.95、T_coop=3 仅用于旧身份校验。公共 solution 文件仍实时核验。配置和执行入口拒绝调度旧身份。未注册 P1 新算法，未改外部算法。
- 修改 [田口入口](../../experiments/run_taguchi_tuning.py)。移除旧搜索、依赖已退役预消融文件的配置解析和运行分支。显式指定 --mode plot 或 compare 才可离线处理旧记录。本次未调用写出图表的历史模式。
- 修改 tests/performance_decoder_equivalence.py，将原比较辅助函数 canonical 就地保留。tests/test_formal_comparison.py 保留离线指标并改查退役身份拒绝执行及历史读取。tests/test_formal_external_integration.py 的可运行集合收缩为四个外部算法。tests/test_formal_preflight.py 的八算法离线夹具显式加入历史身份。
- 删除 src/algorithms/ 下的 wip_graph_dual_population.py、wip_graph_dual_population_wo_ac.py、wip_graph_dual_population_wo_hlns.py、wip_graph_dual_population_wo_mgs.py。删除前逐一对照 HEAD 原字节。没有复制、包装或重新映射旧算法。
- 原地将 43 个依赖退役机制的测试、诊断、旧调度脚本和辅助文件加后缀 .legacy，停止 Python 导入和自动发现。完整逐文件映射及四个删除文件的原哈希见 [retired.json](retired.json)，43 份原文逐字节一致。依赖旧类的混合正式测试原版还可从 HEAD 查阅。
- 本目录新增 protect.py、before.json、before_status.txt、after_status.txt、diff.txt、protection.json 用于保护核验，regression.py 与 regression.json 用于历史对照，smoke.py、smoke.json 与 runs/*.json 用于短运行和归档，*.log 为验证输出，report.md 为本报告。

### 算法内部对应表

| 行号 | 入口 | 实现内容 |
|---|---|---|
| 30–79 | Config、Record、Individual | 六参数类型与上下界、精确向上取整、不可变编码与记录引用 |
| 80–125，563–619 | _FIFOScan、P1Scheduler、Evaluator | 仅在阻塞者争抢不足空位时按完工时刻、字符串工件号、工序号选前 f 个。普通完工顺序不变，取件按具体工件。显式 MS，完整解码，正式 analyze 积分，计 FE |
| 130–213 | Resources.dispatch、advance | 重放库存、忙机和工件进度，恢复全局 eligible。只有同机落选、工艺合法且前移后全局首选才产生 OS 编辑 |
| 214–302 | TemporalGraph、sites | 补齐机序和流转，按加工时长或零权算松弛，从全部末工序最大释放事件沿紧弧回溯。用微事件及最后失败检查索引更早机会，机器占用至释放 |
| 303–476 | portions、intervals、phi、earliest、check_inventory、Supply.score | 活动窗裁剪、相邻低库存段保留各段深度、实际补给联系、保守时隙和 S2 可靠性 |
| 477–562 | Candidate、neighborhoods、queues | 单次定向编辑。G1-OS 取关键开工错失机会与关键交接前序的落选者并集。G1-MS 取关键加工缩时与关键开工提前机会并集。N3 仅直接机前驱真实竞争，N4 仅严格缩时，均要求正长度缺口重叠。可靠正分优先，平分及后备随机 |
| 620–731，808–834 | ranking、tournament、crossover、insert、mutate、promising、acceptance、initialize、offspring | 独立初始化，两次排名优先锦标赛，第一父代再比偏好和拥挤度，第二父代只再比拥挤度。POX 同组对称、UX 互补掩码，合法插入或最多两点换机，失败切换。每侧 N 槽 |
| 835–901 | local、search | 每侧从父子合并各层按编码去重，同层随机，最多 ceil(rho_LS N) 个。每中心独立随机起向，交替、耗尽切换、双空停止。支配或偏好改善的权衡接受后重建候选。尝试集跨中心更新保留。所有邻居参与两处选择 |
| 732–794 | environmental、archive、contribution、reconstruct | 种群末层一次拥挤截断，不按目标去重。档案对双目标排序扫描第一层，保留每个非支配点的编码组再去重，逐删重算距离。按最终新点分别计贡献。排除整个人口编码后按偏好引入最多 N/2 个 |
| 795–807，902–954 | Memetic、cooperate、run、run_memetic | 独立停滞计数，同一代末档案，重构复用评价记录。奇数代 M 先，偶数代 S 先。每份实际提交都计 FE，末代先更新联合档案再退出，无重构。输出原生档案、末种群目标、按代与按侧诊断 |

### 研究实现和工程约定

1. P1 移植自 research/buffer_arbitration_stage_a/policy_decoder.py 的 BlockedScan 和 PolicyScheduler，仅提取 P1 分支。公开解码器 src/solution/decoder.py 的 decode、释放体和 analyze 分别从 327、694、790 行进入。历史排序直接用 op.job，规格 §2 明确字符串化，正式数据的 ID 本来就是字符串。容量为正整数，低线按 max(1,ceil(C/3))，显式低线不符拒绝输入。旧 P0 公共文件未改。
2. 资源与图依据 wip_decision_structure_stage_c/structure.py 的 Parent、event_graph_audit_stage_d/audit.py 的 StateView 与 views.py 的 audit_graph。G1 使用 critical_temporal_neighborhood/freeze_plan.py 的 sites 和 generate，包含非相邻的竞争。G1-MS 的提前机会不要求容纳整个加工，且不使用 S2 的保守约束。
3. 供给与 N3/N4 对照 wip_neighborhood_efficiency/build.py 及 shortage_supply_guidance/supply.py 的 Local.proposed、Local.analyze。原 third_party 检查发生在 OS 旋转投影分支，MS 提前返回，不把该条件新加给 N4。N3 无 S2。MS 预测保留父代阻塞延迟，检查物料独占、同刻顺序、容量及 FIFO 重叠。分数仅改变队列次序。
4. 固定中心的严格单向前移和单点换机各自与新编码一一对应，内部按编辑去重，真实提交和全局比较使用完整编码。初始化及遗传保留重复槽，锦标赛内两槽不重复，两次可选同父代。OS 与 MS 交叉共用一次触发。精修范围以单侧 N 为基数，相同编码在本侧当轮只精修一次，跨代不设记忆。父子同时包含该编码记 both。
5. 采用私有 RNG，零跨度维度不计距离，大小≤2 的层均为边界，种群同分可复现随机。档案同目标优先旧代表，再按完整编码字典序，拥挤距离并列时删目标字典序较小的内部点。双方同新点均获贡献。重构即使无可引入解仍清零。排序按槽位另存，不写回个体。
6. 本版不使用评价缓存。未评价的队列只保留编辑和来源，不复制调度。终止代即使恰满仍遵循 §9.2，记录贡献用于诊断，不推进停滞或重构。若遗传或局部阶段中断，按已完成评价进入环境选择及档案，未启动侧保持原样。对源码保留的唯一指令冲突按本轮要求删除四个文件并修订 T32。

## 3. 冻结数据回归

[回归结果](regression.json) 给出历史输入 SHA-256、逐父代目标、计数和每个集合的多出/缺失列表。[回归脚本](regression.py) 从 critical_temporal_neighborhood/candidate_sets.json 取得 18 个父代标识及历史输入摘要，加载 wip_decision_controllability_stage_b/records 下对应 P1 压缩记录。每父代只解码一次，无子代评价。OS/MS 由原始工序与固定键恢复，逐条比对目标、机器、S/C/R、全事件、缓冲事件、阻塞触发和原始依赖。再比较全局 eligible、G1 点和弧，按时间边拓扑重构每个时刻。独立逐微事件扫描所有备选机与索引的第一次机会，含最终失败检查。完整编码按历史 JSON 序列化做 SHA-256 集合差，逐编码核来源及重叠。N3/N4 另读 wip_neighborhood_efficiency/candidate_sets.json，S2 读取 shortage_supply_guidance/local_supply_estimates.json，逐编码检查 ready、new 三时刻、slot、分值、可靠标签、原因和历史全序。历史后备键 26121406 仅用于回归。

下表每行各项比较均相等，四池双向差集均空，来源和 S2 字段差异均为零。MS 机会列为所有备选机的首次提前机会及其中最后失败检查数。

| 父代 | M / S | 节点 / 补弧 | MS 机会 / 末检 | OS A / B / 交 / 并 | MS A / B / 交 / 并 | N3 | N4 / 可靠 / 可靠正 |
|---|---|---|---|---|---|---:|---|
| S1_P1_B1_M | 1034 / 629 | 360 / 82 | 120 / 16 | 17 / 27 / 8 / 36 | 12 / 16 / 5 / 23 | 12 | 20 / 2 / 2 |
| S1_P1_B1_S | 1339 / 269 | 360 / 81 | 146 / 32 | 18 / 18 / 18 / 18 | 28 / 34 / 20 / 42 | 9 | 13 / 1 / 1 |
| S1_P1_B1_trade | 1067 / 464 | 360 / 78 | 130 / 14 | 12 / 8 / 4 / 16 | 19 / 21 / 13 / 27 | 3 | 12 / 3 / 2 |
| S1_P3_B3_M | 1166 / 5100 | 360 / 81 | 96 / 9 | 4 / 31 / 4 / 31 | 13 / 16 / 9 / 20 | 17 | 48 / 6 / 6 |
| S1_P3_B3_S | 1298 / 3559 | 360 / 81 | 120 / 12 | 38 / 92 / 38 / 92 | 27 / 23 / 14 / 36 | 27 | 41 / 2 / 2 |
| S1_P3_B3_trade | 1199 / 3892 | 360 / 82 | 113 / 12 | 26 / 82 / 26 / 82 | 12 / 17 / 9 / 20 | 25 | 33 / 4 / 4 |
| S4_P2_B2_M | 1997 / 8397 | 1080 / 284 | 390 / 49 | 82 / 73 / 32 / 123 | 26 / 37 / 21 / 42 | 45 | 139 / 25 / 25 |
| S4_P2_B2_S | 2070 / 7205 | 1080 / 285 | 415 / 48 | 8 / 20 / 8 / 20 | 23 / 32 / 11 / 44 | 45 | 110 / 28 / 28 |
| S4_P2_B2_trade | 2029 / 8113 | 1080 / 285 | 390 / 49 | 53 / 125 / 53 / 125 | 22 / 47 / 18 / 51 | 48 | 168 / 17 / 17 |
| S4_P3_B1_M | 2263 / 3513 | 1080 / 282 | 441 / 86 | 14 / 20 / 14 / 20 | 39 / 47 / 19 / 67 | 25 | 128 / 18 / 18 |
| S4_P3_B1_S | 2257 / 2377 | 1080 / 282 | 490 / 68 | 16 / 18 / 16 / 18 | 52 / 56 / 34 / 74 | 16 | 97 / 14 / 14 |
| S4_P3_B1_trade | 2158 / 2662 | 1080 / 281 | 481 / 96 | 15 / 30 / 14 / 31 | 36 / 57 / 17 / 76 | 16 | 110 / 19 / 19 |
| S8_P3_B2_M | 3388 / 17653 | 2880 / 806 | 1562 / 196 | 201 / 76 / 38 / 239 | 96 / 108 / 62 / 142 | 50 | 567 / 109 / 109 |
| S8_P3_B2_S | 3386 / 13758 | 2880 / 803 | 1615 / 238 | 257 / 118 / 77 / 298 | 73 / 118 / 51 / 140 | 63 | 508 / 119 / 119 |
| S8_P3_B2_trade | 3278 / 10566 | 2880 / 805 | 1719 / 241 | 4 / 8 / 4 / 8 | 65 / 88 / 36 / 117 | 44 | 449 / 67 / 67 |
| S8_P4_B3_M | 3547 / 14031 | 2880 / 806 | 1534 / 216 | 30 / 92 / 30 / 92 | 84 / 136 / 51 / 169 | 70 | 375 / 53 / 53 |
| S8_P4_B3_S | 3592 / 9462 | 2880 / 808 | 1604 / 198 | 48 / 49 / 48 / 49 | 75 / 103 / 54 / 124 | 41 | 236 / 30 / 30 |
| S8_P4_B3_trade | 3648 / 9594 | 2880 / 813 | 1579 / 168 | 37 / 105 / 37 / 105 | 106 / 94 / 61 / 139 | 52 | 235 / 24 / 24 |
| 合计 | — | 25920 / 7025 | 12945 / 1748 | 880 / 992 / 469 / 1403 | 808 / 1050 / 505 / 1353 | 608 | 3289 / 541 / 540 |

合计 8,640 个派工点，指标均与规格 §12.2 相符。N4 有 2,748 个不可靠候选和 1 个可靠非正分候选，合计 2,749 个后备，全部保留。失败标签可重叠，分别为 no_earlier_slot 2,204，output_capacity 84，input_capacity 2，input_fifo_overlap 158，output_fifo_overlap 52，input_same_tick_order 413，output_same_tick_order 13。

## 4. 确定性、集成与小规模运行

[最终测试日志](tests.log) 中 unittest 47 项通过，失败、错误、跳过均为 0。另有 5 项原编码器/解码器独立检查通过，共 52 项。T01–T32 无缺项。T01–T06 覆盖错误输入、容量、同刻级联、FIFO 与取件分离、历史回归和活动窗口。T07–T14 检验多终点、解阻、补弧、真实竞争、缺口合并和四池。T15–T20 覆盖独立初始化、非对称锦标赛、互补交叉、双向插入、换机回退、重复槽与父子精修。T21–T28 用可控状态和真实小运行核对交替、中心重建、拒绝结果保留、两种截断、双方贡献、单侧和双侧重构。T29–T32 逐代核对 FE、2N 与奇数余量、局部中断、重现性、入口和四文件删除。额外执行 4 项公共事件、8 项正式指标与历史隔离、3 项正式配置与离线分析测试。五算法和八算法的离线夹具仅在临时目录生成，未产生可用于研究的性能数据。

未执行旧版退役算法测试、历史 research 优化脚本、外部优化器运行套件及正式运行。旧结果读取抽查四个历史身份的 S1_P1_B1、seed 10，并未逐份重新验证 96 实例的实验语义。完整性另按文件哈希全查。

### 运行配置与逐次结果

顺序为人工 tiny（四工件两工序，共用一个容量 1 的缓冲），然后六个代表实例。临时测试值 N=6，p_c=0.9，p_m=0.3，rho_LS=0.1，B_LS=4，T_stag=1。停滞阈值刻意设为 1 以触发边界。每次 FE_max=实际 FE=完整解码=93，其中初始化 12。M、S 分列遗传/局部 FE，重构列为触发次数/实际替换人数。各行链接包含完整编码、六参数、源码摘要、逐代计数及档案来源。

| 运行 | 完整代 / 末代 FE | M 遗传 / 局部 | S 遗传 / 局部 | M 重构 | S 重构 | 秒 | 最终档案 (Makespan, Shortage) |
|---|---|---|---|---|---|---:|---|
| [tiny_5](runs/tiny_5.json) | 6 / 3 | 39 / 0 | 36 / 6 | 6 / 3 | 6 / 2 | 0.021 | (18,1) |
| [tiny_17](runs/tiny_17.json) | 6 / 3 | 39 / 0 | 36 / 6 | 6 / 2 | 6 / 1 | 0.021 | (18,1) |
| [S1_P1_B1_5](runs/S1_P1_B1_5.json) | 4 / 1 | 25 / 16 | 24 / 16 | 0 / 0 | 1 / 1 | 0.311 | (971,495) (1000,445) (1023,405) |
| [S1_P1_B1_17](runs/S1_P1_B1_17.json) | 4 / 1 | 25 / 16 | 24 / 16 | 3 / 7 | 0 / 0 | 0.309 | (1005,538) (1071,461) (1127,449) (1157,437) |
| [S1_P3_B3_5](runs/S1_P3_B3_5.json) | 4 / 1 | 25 / 16 | 24 / 16 | 0 / 0 | 3 / 8 | 0.308 | (1104,4216) (1110,4045) (1118,3631) (1122,3568) (1138,3441) (1163,3106) |
| [S1_P3_B3_17](runs/S1_P3_B3_17.json) | 4 / 1 | 25 / 16 | 24 / 16 | 1 / 3 | 1 / 3 | 0.314 | (1158,4262) (1198,3549) (1210,3430) (1291,3354) (1325,3022) |
| [S4_P2_B2_5](runs/S4_P2_B2_5.json) | 4 / 1 | 25 / 16 | 24 / 16 | 1 / 3 | 1 / 2 | 1.271 | (2023,6181) (2045,6071) (2062,5636) (2085,5336) |
| [S4_P2_B2_17](runs/S4_P2_B2_17.json) | 4 / 1 | 25 / 16 | 24 / 16 | 0 / 0 | 2 / 4 | 1.259 | (1956,6652) (1993,5886) |
| [S4_P3_B1_5](runs/S4_P3_B1_5.json) | 4 / 1 | 25 / 16 | 24 / 16 | 2 / 2 | 1 / 2 | 1.296 | (1958,2572) (1959,2407) |
| [S4_P3_B1_17](runs/S4_P3_B1_17.json) | 4 / 1 | 25 / 16 | 24 / 16 | 1 / 2 | 0 / 0 | 1.342 | (2084,3229) (2088,2311) (2090,1760) (2120,1755) (2149,1657) |
| [S8_P3_B2_5](runs/S8_P3_B2_5.json) | 4 / 1 | 25 / 16 | 24 / 16 | 1 / 1 | 1 / 2 | 5.568 | (3190,13341) (3208,11591) (3268,11328) (3303,11213) (3336,11120) |
| [S8_P3_B2_17](runs/S8_P3_B2_17.json) | 4 / 1 | 25 / 16 | 24 / 16 | 1 / 1 | 3 / 8 | 6.205 | (3206,11507) (3211,11127) (3274,10995) |
| [S8_P4_B3_5](runs/S8_P4_B3_5.json) | 4 / 1 | 25 / 16 | 24 / 16 | 0 / 0 | 1 / 3 | 6.050 | (3588,11327) (3621,10661) (3673,10374) (3719,9820) (3847,9810) (3874,9439) |
| [S8_P4_B3_17](runs/S8_P4_B3_17.json) | 4 / 1 | 25 / 16 | 24 / 16 | 0 / 0 | 1 / 3 | 5.647 | (3451,14104) (3485,12890) (3527,11045) (3566,10356) (3754,10230) (3877,10114) |

六个代表实例的 12 次运行中，M 侧选中仅父代、仅子代、父子均有的编码分别 15、16、17 个，S 侧为 17、20、11 个。每次的 final_population_points 记录两个种群的末代居民目标。下表汇总这 12 次的局部过程。候选数为各次构队列的池大小之和，重建后会重新计入，并非跨中心去重数量。每次调用均从随机方向开始，96 次相等是这些短运行的实际结果，没有硬性配额。

| 邻域 | 构建候选 | FE | 支配接受 | 偏好权衡接受 | 拒绝 | 更新率 |
|---|---:|---:|---:|---:|---:|---:|
| G1-OS |4551|96|17|14|65|32.29%|
| G1-MS |7497|96|24|21|51|46.88%|
| N3 |3183|96|27|7|62|35.42%|
| N4-S2 |16114|96|24|8|64|33.33%|

### 执行轨迹

- [S1_P1_B1，seed 5](runs/S1_P1_B1_5.json) 第 1 代从 FE 12 到 32，先 M 后 S。各侧交叉 2 对，生成 6 个子代，选中 1 个子代精修 4 次，各侧环境选择输入 16。M 更新中心 3 次，S 更新 2 次。联合档案输入 3+8+12=23，输出 4 点，贡献为 3 和 1，双方不重构。
- 同运行第 3 代贡献为 1 和 0，S 侧单独触发，实际引入 M 侧 G1-OS 产生的 (1000,445)，保留 5 个原居民。第 5 代从 FE 92 开始，M 只评价一个子代，旧档案 3 点加该子代联合更新，最终 3 点，S 未启动，没有超限。
- [tiny，seed 5](runs/tiny_5.json) 首代双方同时触发，各自从同一档案引入 (18,1)，来源 init:S:5。整次运行 M 局部无可用候选，未用其他算子补齐，仍完成 6 代，末代 3 FE。该例也说明重构不保证跨侧迁移。
- 开发时曾在输出源码摘要时遇到名称引用错误，修复后使用模块路径直接取指纹并重跑整批。已核对最终 14 份结果指纹与当前算法文件相同。耗时为本机观测，不能保证跨机器相同。

## 5. 保护、历史复现与待统一事项

[修改前](before_status.txt) 和 [修改后](after_status.txt) 均为 master，HEAD 未变。前快照建立时已创建验证目录及保护脚本。原来有 9 个已修改的 .DS_Store 和 experiments/results/formal_comparison/analysis/latest.json、未跟踪的正式分析及图表 93f2c100c9773bc78b99 和研究资料。没有覆盖它们。[Git diff](diff.txt) 的工作树汇总为 63 文件，新增 68 行，删除 14,237 行。该统计包括原有未提交变动，仅统计已跟踪路径，未暂存的 .legacy 移动在这里显示为原路径删除，新文件也不会出现在该统计内。完整增减以 [保护清单](protection.json) 和 [退役清单](retired.json) 为准。未提交、未推送。

保护脚本在修改前后遍历除 .git 与本验证目录外的工作区，常规文件按 SHA-256，符号链接按目标字符串对照。38,213 个原有路径，允许 6 项修改、4 项明确删除、43 项原样改后缀，允许新算法和两份测试。未授权差异为 0。正式结果 7,740/7,740、田口 4,034/4,034、原 research 2,746/2,746、正式实例 96/96、公共 solution 9/9 一致。git diff --check 通过。

活动注册表与 Python 导入已分离，旧名称仍出现在历史校验元数据和历史文件中。research 下直接引用旧模块的 9 个文件保持原样，分别为 crossover_goal/variants.py，dual_population_goal/{run,variants,test_variants}.py，event_graph_audit_stage_d/audit.py，mgs_neighborhood_stage2a/run.py，resource_decision_audit/trace_decisions.py，wip_decision_controllability_stage_b/stage_b.py，wip_decision_structure_stage_c/structure.py。依赖这些模块的下游历史脚本也可能无法在新版工作树直接运行。未改写其算法身份。另有原有的 experiments/diagnostics/core_ps_gate_readout.py 依赖基线已缺失的 run_core_ps_integration_gate，属于此前的离线读出脚本，未修改或验证。此前已有的 __pycache__ 文件未清理，旧模块源码已不存在。

若需查看旧研究，在仓库根目录执行下列命令导出至隔离目录。历史研究及未跟踪数据需按原研究指纹核对后复制，不能只依赖 Git。该方法恢复基线已有的旧模块，不会自动补齐更早缺失的脚本。

```sh
old=$(mktemp -d)
git archive 0fa375a3dbbc1cd9198df1563d4fa2a5ccd7676a | tar -x -C "$old"
cp -R research "$old/"
```

正式对比前需确定新算法参数、P1 统一评价、外部算法逻辑 FE 与缓存口径、代内快照可见性和独立结果身份。当前只记录真实代末档案，不伪造每 2,000 FE 快照。未计算跨 P0/P1 的 HV、IGD，也未进行参数、性能或消融推断。短运行未覆盖长预算下的内存与耗时上限。

## 6. 复现命令

从仓库根目录运行。验证脚本仅更新本验证目录的派生结果。原始 before.json 不应重建。保护复查针对本次工作区快照，后续正常开发也会被报告为变更。

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
V=research/memetic_v1_validation
python3 -B "$V/regression.py"
python3 -B "$V/smoke.py"
python3 -B -m unittest -v tests.test_wip_dual_population_memetic tests.test_decoder_provenance tests.test_formal_comparison tests.test_formal_preflight.PreflightTests.test_formal_task_selection tests.test_formal_preflight.PreflightTests.test_batch_identity_invariance_and_dependencies tests.test_formal_preflight.PreflightTests.test_five_and_eight_fixture_analysis_no_search
python3 -B tests/test_encoder_decoder_operation_priority.py
python3 -B "$V/protect.py" after "$V/before.json"
git diff --check
```

单独调用示例，仍使用临时参数。

```python
import json
from pathlib import Path
from src.algorithms.wip_dual_population_memetic import Config, run_memetic

path = Path("data/final_benchmark/instances/WIPHFSP_S1_P1_B1.json")
data = json.loads(path.read_text())
result = run_memetic(data["operations"], data["buffers"], Config(6, .9, .3, .1, 4, 1),
                      FE_max=93, seed=5, instance="S1_P1_B1")
print(result["final_archive"])
```
