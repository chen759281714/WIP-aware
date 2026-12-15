# 独立阈值实验复现

从仓库根目录运行。需要 Python、NumPy、SciPy 和 Matplotlib。已有冻结抽样不需重建。抽样源、排除指纹和全池文件哈希保存在 `candidate_pool.json`，最终 192 个 ID 与子种子保存在 `sample_manifest.json`。抽样实现为 `freeze.py`，检测到已有冻结清单时会退出。

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -m research.shortage_threshold_independent.run --workers 5
MPLCONFIGDIR=/tmp/wip_shortage_validity_mpl PYTHONDONTWRITEBYTECODE=1 python3 -m research.shortage_threshold_independent.analyze
```

第一步复现原始固定随机调度。第二步可直接使用已有的 192 个原始 gzip 文件，生成实例级、分层和逐容量统计以及图表，并校验任务起点的保护指纹。每个 gzip 文件含 40 个带原始 OS/MS、seed、Makespan 和事件轨迹的记录，`results/raw_sha256.json` 列出文件校验和。

- [研究报告](report.md)
- [冻结设计](design.md)
- [英文学术 LaTeX](paper_en.tex) 与 [核心表](threshold_table.tex)
- [保护记录](protection.json)

LaTeX 片段使用 `amsmath` 与 `booktabs`。将两个 .tex 文件置于论文编译目录，或在 `\input` 中调整表路径。
