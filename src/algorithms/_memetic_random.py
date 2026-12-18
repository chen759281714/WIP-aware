"""WO-MGS 和 WO-SGS 共用的无放回随机邻域，只读取编码和机器可选集。"""
from bisect import bisect_right

from .wip_dual_population_memetic import Candidate, Memetic

RANDOM_NAMES = ("Random-OS", "Random-MS")


class ForwardInsertions:
    """用每道工序的累计位置数索引全部合法前移，无需展开二次规模的 OS 池。"""

    def __init__(self, order, rng):
        self.rng = rng
        self.ends = []
        self.swaps = {}
        self.remaining = 0
        lower = {}
        for old, (job, _) in enumerate(order):
            # 同一工件的上道工序之后，至当前位置之前，空区间贡献 0。
            self.remaining += old - lower.get(job, 0)
            self.ends.append(self.remaining)
            lower[job] = old + 1

    def __len__(self):
        return self.remaining

    def pop(self):
        if not self.remaining:
            raise IndexError("随机前移候选已耗尽")
        # 惰性 Fisher-Yates。每个编号对应唯一的 (old, new) 和唯一子编码。
        k = self.rng.randrange(self.remaining)
        rank = self.swaps.get(k, k)
        self.remaining -= 1
        last = self.swaps.pop(self.remaining, self.remaining)
        if k != self.remaining:
            self.swaps[k] = last
        old = bisect_right(self.ends, rank)
        new = old - (self.ends[old] - rank)
        return Candidate(("OS", old, new))


class RandomNeighborhood(Memetic):
    """只替换指定方向的候选队列，精修过程和接受条件沿用 Full。"""

    random_side: int
    extra_sources = (__file__,)

    def local_queues(self, center, direction):
        if direction != self.random_side:
            return super().local_queues(center, direction)
        order, machines = center.key
        # 每个可替换的 (工序, 目标机器) 占一个槽位，允许加工时间变长。
        moves = [Candidate(("MS", job, op, machine))
                 for (job, op), current in zip(self.ev.index, machines)
                 for machine in self.ev.ops[job][op]["machines"] if machine != current]
        self.rng.shuffle(moves)
        return ForwardInsertions(order, self.rng), moves
