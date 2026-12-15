# 离线复现

从仓库根目录运行。数据来自上一级冻结 manifest、固定调度的 gzip 记录和事件。依赖当前 Python 环境中的 NumPy、SciPy、Matplotlib。样本和研究设计已冻结。唯一工作输出目录为本目录。

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest research.shortage_paper_evidence.component_analysis.test_components
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -m research.shortage_paper_evidence.component_analysis.analyze
MPLCONFIGDIR=/tmp/wip_shortage_validity_mpl PYTHONDONTWRITEBYTECODE=1 python3 -m research.shortage_paper_evidence.component_analysis.cases
MPLCONFIGDIR=/tmp/wip_shortage_validity_mpl PYTHONDONTWRITEBYTECODE=1 python3 -m research.shortage_paper_evidence.component_analysis.verify
```

核验器重复离线分析并验证统计、案例与图的散列一致，再与本轮起点的保护清单比对。原 gzip 记录和源实例的逐文件哈希包含在清单内。不同 Matplotlib 或字体版本可能改变 PNG 字节。

- [设计](design.md)
- [研究报告](report.md)
- [论文含义](paper_implications.md)
- [保护记录](protection.json)
