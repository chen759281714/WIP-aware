"""WO-MGS 仅将 Makespan 方向的 G1-OS、G1-MS 替换为随机合法邻域。"""
from . import wip_dual_population_memetic as full
from ._memetic_random import RANDOM_NAMES, RandomNeighborhood

VERSION = full.VERSION + "_WO_MGS"


class WithoutMGS(RandomNeighborhood):
    version = VERSION
    extra_sources = RandomNeighborhood.extra_sources + (__file__,)
    random_side = 0
    local_names = (RANDOM_NAMES, full.NAMES[1])


def run_memetic(operations, buffers, config=full.Config(), *, FE_max, seed, instance="anonymous"):
    return WithoutMGS(operations, buffers, config, FE_max=FE_max, seed=seed, instance=instance).run()
