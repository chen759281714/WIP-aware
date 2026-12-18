"""WO-AC 保留原生档案与贡献统计，关闭档案引导的种群重构。"""
from . import wip_dual_population_memetic as full

VERSION = full.VERSION + "_WO_AC"


class WithoutAC(full.Memetic):
    version = VERSION
    extra_sources = (__file__,)

    def cooperate(self, contributions):
        # 仅记录连续无贡献代数，达到 T_stag 也不迁移、不重新排序、不消耗随机数。
        for i, count in enumerate(contributions):
            self.stale[i] = 0 if count else self.stale[i] + 1
        return {}


def run_memetic(operations, buffers, config=full.Config(), *, FE_max, seed, instance="anonymous"):
    return WithoutAC(operations, buffers, config, FE_max=FE_max, seed=seed, instance=instance).run()
