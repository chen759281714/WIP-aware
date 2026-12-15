# Shortage 供给筛选复现

[中文报告](report.md) · [冻结协议](protocol.md) · [结果汇总](summary.json) · [保护检查](protection.json)

项目基线为 master，提交 0fa375a3dbbc1cd9198df1563d4fa2a5ccd7676a，运行环境 Python 3.9.6，使用项目模块和标准库。B 的逐父代 P1 档案提供现场，C 的原缺口及供应、已选编辑和逐次重放用于候选来源及历史复核，D 的完整编码和恢复结果用于交叉对账。阶段 A 的 PolicyScheduler 按 P1 运行。所用源码路径由 supply.py 和保护清单记录。

## 文件

| 内容 | 文件 |
|---|---|
| 原候选评分、原始关联与推演 | [candidate_scores.csv](candidate_scores.csv)、[local_supply_estimates.json](local_supply_estimates.json) |
| 确定性计算和历史对照 | [mechanism_tests.json](mechanism_tests.json)、[historical_validation.csv](historical_validation.csv)、[historical_check.json](historical_check.json) |
| 方案排序和四档预算前缀 | [frozen_selection.json](frozen_selection.json) |
| 去重真实结果 | [evaluation_results.csv](evaluation_results.csv)、cache.jsonl、main_done.json、extended_done.json |
| 分父代、分种子实验和扩展结果 | [budget_comparison.csv](budget_comparison.csv)、[extended_ms_candidates.csv](extended_ms_candidates.csv)、[extended_ms_comparison.csv](extended_ms_comparison.csv) |
| 典型个案与耗时 | [counterexamples.json](counterexamples.json)、[runtime_summary.json](runtime_summary.json)、screen_times.json |
| 独立核验 | [checks.json](checks.json)、before.json、protection.json |

parent 与 code 联合定位一个完整编码，edit 为可逆的父代内编辑描述。OS 从零基原位置取出后插入新位置。MS 为工件、零基工序、目标机器。用 B 对应父代 OS/MS 经 stage_b.resolve 恢复。按 Encoder 的 MS 索引顺序拼接 OS 与 MS 值序列，以紧凑 JSON 做 SHA-256。sources 保留全部来源，target 为规范化的供给者。prior 为对应的 OS 竞争赢家。时刻数组顺序为 S、C、R。shifts 三元组为起点、终点、累计供给差。无可靠空档或第三者先获选时分数缺失。reliable=false 且有积分时只作诊断。actual_advance、gain_S、gain_M、buffer_gain 与 episode_gain 均以父减子为正。新评价记录采用解码及评分的真实耗时，缓存命中不填耗时。B 仅有双目标时空白局部量表示缺测。

## 在已有结果上核验

在本目录使用以下命令检查。它从原始候选重建编码、用另一种端点扫描核查积分、重排候选与核对缓存。只更新 checks.json。

~~~sh
python3 -B verify.py
~~~

## 从头复现

在仓库 research 下新建一个空的同级目录，将本目录内全部 Python 文件与 protocol.md 复制过去，在新目录依次运行。若使用不同目录名，冻结文件中相对路径及其哈希会不同。原评分及排序不依赖计时。阶段 C/D 必须存在；没有在线资源依赖。不要在已交付的目录重建冻结计划。已有计划受写入保护。

~~~sh
python3 -B protect.py before before.json
python3 -B freeze.py
python3 -B evaluate.py historical
python3 -B evaluate.py main
python3 -B evaluate.py extended
python3 -B analyze.py
python3 -B verify.py
python3 -B protect.py after before.json
~~~

freeze.py 在生成冻结计划前自动执行八类检查。evaluate.py 在开始前重验计划来源和历史复核；以 cache.jsonl 的完整行作为断点，按父代和完整编码跳过已存结果。analyze.py 的时间核算使用真实候选再生成及已保存的投影、检查、排序和解码计时。汇总中每三个同实例父代组成一个实例组。S0.1 至 S0.5 对应五条序列，比较表含各自独立行，summary.json 先按父代平均。四档预算为嵌套前缀，不能相加计算真实 FE。
