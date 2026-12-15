# Shortage 小论文证据复现

冻结抽样已发布于 `sample_manifest.json` 和 `sample_manifest.sha256`。执行程序对读取的数据做哈希校验。候选物理结构和原始历史记录仅通过只读接口访问。执行目录为仓库根目录。

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -m research.shortage_paper_evidence.run --smoke
PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python3 -m research.shortage_paper_evidence.run --workers 5
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/wip_shortage_validity_mpl python3 -m research.shortage_paper_evidence.history
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/wip_shortage_validity_mpl python3 -m research.shortage_paper_evidence.analyze
```

统计依赖 NumPy、SciPy、Matplotlib。最后一步校验受保护文件。主运行输出以实例为单位压缩存储，含编码、哈希、独立状态统计和缓冲事件。冻结程序为 `freeze.py`，已存在清单时会拒绝重建。重跑直接使用仓库中本轮清单。
