# 复现说明

从仓库根目录运行。只读输入为现有正式实例与档案。固定复解码产物写入本目录 results。

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest research.shortage_validity.test_states research.shortage_validity.test_scenarios
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -m research.shortage_validity.run
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/wip_shortage_validity_mpl python3 -m research.shortage_validity.summarize
```

统计与绘图使用 NumPy、SciPy、Matplotlib。已保存的保护清单对应本轮研究起始状态，重跑会对该清单进行严格比对。
