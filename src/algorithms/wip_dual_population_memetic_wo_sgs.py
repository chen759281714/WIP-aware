"""WO-SGS 仅将 Shortage 方向的 N3、N4-S2 替换为随机合法邻域。"""
from . import wip_dual_population_memetic as full
from ._memetic_random import RANDOM_NAMES, RandomNeighborhood

VERSION = full.VERSION + "_WO_SGS"


class WithoutSGS(RandomNeighborhood):
    version = VERSION
    extra_sources = RandomNeighborhood.extra_sources + (__file__,)
    random_side = 1
    local_names = (full.NAMES[0], RANDOM_NAMES)


def run_memetic(operations, buffers, config=full.Config(), *, FE_max, seed, instance="anonymous"):
    return WithoutSGS(operations, buffers, config, FE_max=FE_max, seed=seed, instance=instance).run()
