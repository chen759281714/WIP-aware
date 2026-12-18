"""WO-DP 使用单个 2N 种群，保留容量 N 的原生档案及四种定向邻域。"""
from dataclasses import replace

from . import wip_dual_population_memetic as full
from .wip_dual_population_memetic_wo_ac import WithoutAC

VERSION = full.VERSION + "_WO_DP"


class WithoutDP(WithoutAC):
    version = VERSION
    extra_sources = WithoutAC.extra_sources + (__file__,)
    labels = "P"
    first_preferences = (None,)  # 两个亲本均按非支配等级、拥挤距离进行锦标赛。

    def search_counters(self, i):
        stats = full.counters(i, full.NAMES[0] + full.NAMES[1])
        stats["direction_objects"] = dict(M=0, S=0)
        return stats

    def local_plan(self, i, children, stats):
        # 按整个种群的规模一次取整，避免分别取整后相加。原配置及档案容量不变。
        limit = replace(self.cfg, N=self.population_size).local_count
        focus = full.promising(self.pop[i], children, limit, self.rng)
        self.rng.shuffle(focus)
        # 随机起始方向，交替分配，奇数名额和预算截断均不固定偏向某个目标。
        first = self.rng.randrange(2) if focus else 0
        plan = [(x, (first + k) % 2) for k, x in enumerate(focus)]
        stats["direction_selected"] = {name: sum(d == side for _, d in plan)
                                       for side, name in enumerate("MS")}
        return plan

    def local(self, center, i, stats, generation):
        stats["direction_objects"]["MS"[i]] += 1
        return super().local(center, i, stats, generation)


def run_memetic(operations, buffers, config=full.Config(), *, FE_max, seed, instance="anonymous"):
    return WithoutDP(operations, buffers, config, FE_max=FE_max, seed=seed, instance=instance).run()
