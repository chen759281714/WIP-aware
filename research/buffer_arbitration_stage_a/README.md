# WIP-aware HFSP 阶段 A

研究解码器以当前 `master` 提交 `0fa375a3dbbc1cd9198df1563d4fa2a5ccd7676a` 的正式实现为共同基底。脚本和输出位于本目录，正式文件及历史审计保持原状。

从仓库根目录运行，使用 Python 3.9 或更高版本和标准库。

```sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
python3 research/buffer_arbitration_stage_a/run.py
python3 research/buffer_arbitration_stage_a/verify_outputs.py
```

样本固定为阶段 2A 六个实例的 18 个冻结父代。父代 seed、完整 OS/MS、实例和校验都保存在压缩原始结果。两种机器重命名是按字符串排名逆序、按排序后的标识循环右移映射值（首标识映射到第二，末标识映射到第一）。它们是确定性的。假设竞争父代不足 6 或竞争实例不足 3，预设才用 `26120800+实例序号` 生成少量补充，本轮未触发。每个基准父代的原名解码计时使用 5 次，轮换政策顺序，缓存目标值不替代实际解码。

| 文件 | 内容 |
|---|---|
| `report.md` | 机制、合法性、重命名、配对与基线结论 |
| `design.json`、`policy_spec.md` | 试验口径和三项仲裁规范 |
| `policy_decoder.py`、`case_specs.py` | 隔离研究解码适配层及五个确定性用例 |
| `run.py`、`verify_outputs.py` | 重放、独立合法性验证、聚合，以及输出和保护复核 |
| `cases.json` | 五个小例子的完整输入、事件、候选、触发关系、结果和重命名摘要 |
| `benchmark_raw.json.gz` | 逐父代调度、库存轨迹、事件、仲裁赢家和配对上下文 |
| `paired_results.csv` | 18 父代 × 3 对规则，目标、结构、等待和计时 |
| `rename_invariance.json` | 重命名映射、归一化逐项结果及首个变更工序 |
| `summary.json` | 总体、按实例配对、竞争候选数、运行时间及重命名统计 |
| `protection.json` | Git 版本和状态、195 份源码及历史输入 SHA-256、7,739 份正式结果文件大小/mtime |

配对差值按左策略减右策略，目标及总阻塞负数为下降。库存轨迹包含所有同刻微观事件。每次竞争以同一缓冲同一扫描为单位；比较策略时按缓冲和触发取件的工序对齐，分开记录同状态赢家变化、状态已不同和单侧有记录。样本内的事件计数用来追踪传播，不当作独立统计样本。
