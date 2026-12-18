"""WIP-aware HFSP 异构双种群模因算法 V1.1。运行入口 run_memetic。

基因是不可变的 (OS, MS) 元组。MS 始终按 Encoder.ms_index_order 展开。
所有个体共用当前实例，评价记录只读使用，排序元数据仅属于当前槽位。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from time import perf_counter

from src.algorithms import comparison_common
from src.solution import decoder, encoder
from src.solution.decoder import StageBufferWIPScheduler, DecodeProvenance
from src.solution.encoder import Encoder
from src.algorithms.comparison_common import dominates, fronts

VERSION = "WIP_DUAL_POPULATION_MEMETIC_V1.1"
Gene = tuple[tuple[tuple[str, int], ...], tuple[str, ...]]
NAMES = (("G1-OS", "G1-MS"), ("N3", "N4-S2"))


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Config:
    """默认值取第三轮事后选取的 9 个实例（P2–P4）的 HV 主效应推荐水平。"""
    N: int = 100
    p_c: float = 0.60
    p_m: float = 0.50
    rho_LS: float = 0.10
    B_LS: int = 2
    T_stag: int = 3

    def __post_init__(self):
        for name in ("N", "B_LS", "T_stag"):
            x = getattr(self, name)
            if type(x) is not int or x < 1:
                raise ValueError(f"{name} 必须是正整数")
        if self.N % 2:
            raise ValueError("N 必须为偶数")
        for name in ("p_c", "p_m", "rho_LS"):
            x = getattr(self, name)
            if type(x) not in (int, float) or not 0 <= x <= 1:
                raise ValueError(f"{name} 必须在 [0,1] 内")

    @property
    def local_count(self):
        return math.ceil(Fraction(str(self.rho_LS)) * self.N)


@dataclass(frozen=True)
class Record:
    instance: str
    trace: DecodeProvenance
    shortage: dict
    policy: str = "P1"


@dataclass(frozen=True, eq=False)
class Individual:
    key: Gene
    objectives: tuple
    record: Record
    origin: str

    def export(self):
        return dict(OS=self.key[0], MS=self.key[1], objectives=self.objectives,
                    origin=self.origin, code=fingerprint(self.key))


# 仅对精修中心重放真实微事件，不重新裁决调度、不调用第二次解码。
def operation(event):
    return event.job, event.op_idx


class Resources:
    def __init__(self, x, ops, buffers, index):
        self.ops, self.cfg = ops, buffers
        self.order, machines = x.key
        self.ms = dict(zip(index, machines))
        self.ranks = {v: i for i, v in enumerate(self.order)}
        self.trace = tr = x.record.trace
        self.events, self.ids = tr.events, tr.op_events
        self.rows, self.previous, self.takes = {}, {}, {}
        self.devices = defaultdict(list)
        for e in self.events.values():
            if e.kind == "start":
                v = operation(e)
                ids = self.ids[v]
                self.rows[v] = (e.machine, e.time, self.events[ids["complete"]].time,
                                self.events[ids["release"]].time)
                seq = self.devices[e.machine]
                if seq:
                    self.previous[v] = seq[-1]
                seq.append(v)
        self.logs = {b: [vars(e) for e in log] for b, log in tr.buffer_events.items()}
        for log in self.logs.values():
            for e in log:
                if e["action"] == "take":
                    self.takes[operation(self.events[e["cause_event_id"]])] = e
        self.unblock = {operation(self.events[e.dst_event_id]): operation(self.events[e.src_event_id])
                        for e in tr.active_dependencies if e.kind == "unblocking"}
        self.stats = x.record.shortage
        self.low = self.stats["per_buffer_low_wip"]
        self.roles = {}

    def dispatch(self):
        """按 Start 之前的实际状态恢复全局就绪集。最后失败检查由 sites 单独索引。"""
        if self.roles:
            return self.roles
        stock = {b: set(cfg.get("init_content") or ()) for b, cfg in self.cfg.items()}
        busy, progress = {}, dict.fromkeys(self.ops, 0)
        for e in self.events.values():
            v = operation(e)
            if e.kind == "release":
                if busy.pop(e.machine) != v:
                    raise ValueError(f"机器释放关系不一致 {e}")
                b = self.ops[e.job][e.op_idx].get("buffer_out")
                if b is not None:
                    stock[b].add(e.job)
            elif e.kind == "start":
                pool = []
                for j, i in progress.items():
                    if i == len(self.ops[j]):
                        continue
                    u = (j, i)
                    m = self.ms[u]
                    b = self.ops[j][i].get("buffer_in")
                    if m not in busy and (b is None or j in stock[b]):
                        pool.append((u, m, b, self.ranks[u], True, True))
                pool.sort(key=lambda row: row[3])
                if not pool or pool[0][0] != v:
                    raise ValueError(f"派工重放失败 {e}")
                self.roles[v] = pool
                if pool[0][2] is not None:
                    stock[pool[0][2]].remove(e.job)
                progress[e.job] += 1
                busy[e.machine] = v
        return self.roles

    def machine_choices(self, v):
        m, s, c, _ = self.rows[v]
        for other, duration in self.ops[v[0]][v[1]]["machines"].items():
            if other != m:
                yield other, duration - (c-s)

    def advance(self, a, v):
        i, j = self.ranks[v], self.ranks[a]
        if self.ms[a] != self.ms[v] or i <= j or (v[1] and self.ranks[v[0], v[1]-1] >= j):
            return None
        pool = self.dispatch()[a]
        if not any(x[0] == v for x in pool):
            return None
        # 前移后 [j,i) 整体右移，v 必须排在全局候选最前面。
        if any(r + int(j <= r < i) <= j for u, _, _, r, *_ in pool if u != v):
            return None
        return ("OS", i, j)


class TemporalGraph:
    """以真实解阻记录为准，补全所有已实现的机器和工件关系。"""
    def __init__(self, p):
        events, ids = p.events, p.ids
        self.edges = {(e.src_event_id, e.dst_event_id, e.kind) for e in p.trace.active_dependencies}
        old_size = len(self.edges)
        for v, u in p.previous.items():
            self.edges.add((ids[u]["release"], ids[v]["start"], "machine"))
        for (j, i), take in p.takes.items():
            if i:
                self.edges.add((ids[j, i-1]["release"], take["cause_event_id"], "wip"))
        self.added = len(self.edges) - old_size
        self.slack = {}
        incoming = defaultdict(list)
        for edge in self.edges:
            a, b, kind = edge
            e = events[a]
            weight = p.ops[e.job][e.op_idx]["machines"][e.machine] if kind == "processing" else 0
            slack = events[b].time - e.time - weight
            if a >= b or slack < 0:
                raise ValueError(f"非法时间依赖 {edge}")
            self.slack[edge] = slack
            if slack == 0:
                incoming[b].append(edge)
        end = max(e.time for e in events.values())
        self.roots = {e.event_id for e in events.values() if e.kind == "release"
                      and e.time == end and e.op_idx == len(p.ops[e.job])-1}
        self.nodes, self.arcs = set(self.roots), set()
        stack = list(self.roots)
        while stack:
            for edge in incoming[stack.pop()]:
                self.arcs.add(edge)
                if edge[0] not in self.nodes:
                    self.nodes.add(edge[0])
                    stack.append(edge[0])
        self.starts = {v for v in ids if ids[v]["start"] in self.nodes}
        self.processing = {operation(events[x]) for x, _, k in self.arcs if k == "processing"}
        self.hand = {operation(events[x]): (x, y) for x, y, k in self.arcs if k == "machine"}


def sites(p):
    """2i 表示真实开工 i 之前，2i+1 表示该时刻所有微事件后最后一次派工检查。"""
    ends, markers, put = defaultdict(int), {}, {}
    for i, e in p.events.items():
        ends[e.time] = max(ends[e.time], i)
        if e.kind == "start":
            markers[2*i] = e.time
    for b, log in p.logs.items():
        for e in log:
            ends[e["time"]] = max(ends[e["time"]], e["event_id"])
            if e["action"] == "put":
                put[b, e["job"]] = e["event_id"]
    for t, i in ends.items():
        markers[2*i+1] = t
    keys = sorted(markers)
    free = defaultdict(list)
    for m, seq in p.devices.items():
        last = -1
        for v in seq:
            free[m].append((last, 2*p.ids[v]["start"]))
            last = 2*p.ids[v]["release"]
        free[m].append((last, math.inf))

    def ready(v):
        j, i = v
        b = p.ops[j][i].get("buffer_in")
        if b is None:
            return -1
        z = put.get((b, j), -1)
        if z < 0 and j in (p.cfg[b].get("init_content") or ()):
            return -1
        if not (i and p.ids[j, i-1]["release"] < z < p.ids[v]["start"] and p.takes[v]["job"] == j):
            raise ValueError(f"入库或取件事件缺失 {v}")
        return 2*z

    def earlier(v, m, r):
        for start, end in free.get(m, [(-1, math.inf)]):
            if end <= r:
                continue
            pos = bisect_right(keys, max(start, r))
            if pos == len(keys) or markers[keys[pos]] >= p.rows[v][1]:
                break
            if keys[pos] <= end:
                return (markers[keys[pos]], keys[pos], start)
        return None
    return ready, earlier


# 从统一库存轨迹切分活动窗，沿用阶段 C 的正长度片段。
def portions(log, start, end):
    by_time = {e[0]: e[1] for e in log}
    times = sorted(set(by_time) | {start, end})
    current = 0
    results = []
    for a, b in zip(times, times[1:]):
        current = by_time.get(a, current)
        left, right = max(a, start), min(b, end)
        if left < right:
            results.append((left, right, current))
    return results


def intervals(changes):
    events = Counter()
    for old, new in changes:
        events[old] -= 1
        events[new] += 1
    times = sorted(t for t in events if events[t])
    result, delta = [], 0
    for a, b in zip(times, times[1:]):
        delta += events[a]
        if delta:
            result.append((a, b, delta))
    return result


def phi(segments, threshold, shifts, window=None):
    gain = 0
    for a, b, delta in shifts:
        if window:
            a, b = max(a, window[0]), min(b, window[1])
        if b <= a:
            continue
        start = max(0, bisect_right(segments, (a, float("inf"))) - 1)
        for i in range(start, len(segments)):
            x, y, w = segments[i]
            if x >= b:
                break
            overlap = max(0, min(y, b) - max(x, a))
            gain += overlap * (max(0, threshold-w) - max(0, threshold-w-delta))
    return gain


def earliest(slots, ready, duration, delay, old_release):
    for lo, hi in slots:
        start = max(lo, ready)
        release = start + duration + delay
        if release >= old_release:
            break
        if hi is None or release <= hi:
            return start, start + duration, release, (lo, hi)
    return None


def check_inventory(log, edits, capacity, initial):
    # Edited keys are (action, job). Preserve existing micro-order for untouched events.
    if not edits:
        return []
    issues = set()
    events = []
    by_time = defaultdict(list)
    for event in log:
        action, job, t = event["action"], event["job"], event["time"]
        if action == "init":
            continue
        new = edits.get((action, job), t)
        moved = new != t
        position = (-1 if action == "put" else float("inf")) if moved else event["event_id"]
        by_time[new].append((action, job, moved))
        events.append((new, position, action, job))
    stock = set(initial or ())
    for t, position, action, job in sorted(events):
        group = by_time[t]
        if len(group) > 1 and any(x[2] for x in group) and len({x[0] for x in group}) > 1:
            if position == min(e[1] for e in events if e[0] == t):
                if len(stock) + sum(x[0] == "put" for x in group) > capacity or any(
                        x[0] == "take" and x[1] not in stock for x in group):
                    issues.add("same_tick_order")
        if action == "take":
            if job not in stock:
                issues.add("take_before_own_put")
            else:
                stock.remove(job)
        else:
            if job in stock:
                issues.add("duplicate_item")
            if len(stock) >= capacity:
                issues.add("capacity")
            stock.add(job)
    return sorted(issues)


class Supply:
    """连续缺口与供给关联。S2 仅保留原估计器的换机分支。"""
    def __init__(self, p):
        self.p = p
        self.segments, self.gaps, self.links = {}, {}, []
        for b, log in p.logs.items():
            segments = portions([(e["time"], e["level_after"]) for e in log],
                                p.stats["per_buffer_active_start"][b],
                                p.stats["per_buffer_active_end"][b])
            self.segments[b] = segments
            gaps = []
            for x, y, w in segments:
                if w < p.low[b]:
                    if not gaps or gaps[-1][-1][1] != x:
                        gaps.append([])
                    gaps[-1].append((x, y, w))
            puts = [(e["time"], operation(p.events[e["cause_event_id"]]))
                    for e in log if e["action"] == "put"]
            for i, parts in enumerate(gaps):
                a, z = parts[0][0], parts[-1][1]
                tag = f"{b}:{i}"
                area = sum((y-x)*(p.low[b]-w) for x, y, w in parts)
                self.gaps[tag] = parts
                first = True
                for tm, v in puts:
                    if tm < a:
                        continue
                    if tm <= z or first or p.rows[v][1] <= z:
                        self.links.append((tag, b, a, z, area, tm, v))
                    if tm > z:
                        first = False

        self.slots = defaultdict(lambda: [(0, None)])
        self.queues = defaultdict(list)
        for machine, seq in p.devices.items():
            last, free = 0, []
            for op in seq:
                _, s, c, r = p.rows[op]
                if s > last:
                    free.append((last, s))
                last = r
            free.append((last, None))
            self.slots[machine] = free
        for j, i in p.unblock:
            self.queues[p.ops[j][i]["buffer_out"]].append(p.rows[j, i][2:])

    def score(self, edit):
        """原 S2 的单工序换机分支，冻结阻塞延迟，可靠性只影响排序。"""
        _, j, i, dest = edit
        p = self.p
        spec = p.ops[j][i]
        b = spec["buffer_out"]
        _, s, c, r = p.rows[j, i]
        ready = p.rows[j, i-1][3] if i else 0
        slot = earliest(self.slots[dest], ready, spec["machines"][dest], r-c, r)
        if slot is None:
            return dict(reliable=False, S2=None, new=None, reasons=["no_earlier_slot"], ready=ready)
        start, end, release, window = slot
        changes = defaultdict(dict)
        issues = set()
        if s != start and spec.get("buffer_in"):
            changes[spec["buffer_in"]]["take", j] = start
        changes[b]["put", j] = release
        if (j, i) in p.unblock:
            issues.add("fifo_release")
        for buf, edits in changes.items():
            prefix = "output_" if buf == b else "input_"
            cfg = p.cfg[buf]
            errors = check_inventory(p.logs[buf], edits, cfg["capacity"], cfg.get("init_content"))
            issues.update(prefix + x for x in errors)
            for event in p.logs[buf]:
                k = event["action"], event["job"]
                if k in edits:
                    lo, hi = sorted((event["time"], edits[k]))
                    if any(lo <= y and hi >= x for x, y in self.queues[buf]):
                        issues.add(prefix + "fifo_overlap")
        return dict(reliable=not issues, S2=phi(self.segments[b], p.low[b], intervals([(r, release)])),
                    new=slot[:3], slot=window, ready=ready, reasons=sorted(issues))


@dataclass
class Candidate:
    edit: tuple
    sources: list = field(default_factory=list)
    prediction: dict = field(default_factory=dict)

    @property
    def priority(self):
        pred = self.prediction
        return max(0, pred["S2"]) if pred.get("reliable") else 0

    def apply(self, key, positions):
        os, ms = key
        if self.edit[0] == "OS":
            _, old, new = self.edit
            order = list(os)
            order.insert(new, order.pop(old))
            return tuple(order), ms
        _, j, i, m = self.edit
        machines = list(ms)
        machines[positions[j, i]] = m
        return os, tuple(machines)


def neighborhoods(p, side):
    """同一中心下前移或单点换机与子编码一一对应，用编辑键去重，选中才展开。"""
    os, ms = {}, {}
    if side == 0:
        graph = TemporalGraph(p)
        for u, pool in p.dispatch().items():
            for v, machine, *_ in pool[1:]:
                if machine != p.ms[u] or (v not in graph.starts and u not in graph.hand):
                    continue
                e = p.advance(u, v)
                if e:
                    os[e] = Candidate(e, [dict(op=v, winner=u, dispatch=p.ids[u]["start"],
                                               A=p.ids[v]["start"] if v in graph.starts else None,
                                               B=graph.hand.get(u))])
        ready, earlier = sites(p)
        for v, ids in p.ids.items():
            if v not in graph.starts:
                continue
            r = ready(v)
            for m, delta in p.machine_choices(v):
                site = earlier(v, m, r)
                short = delta < 0 and v in graph.processing
                if short or site:
                    e = ("MS", *v, m)
                    ms[e] = Candidate(e, [dict(op=v, delta=delta, ready=r, site=site,
                                               A=(ids["start"], ids["complete"]) if short else None,
                                               B=ids["start"] if site else None)])
    elif side == 1:
        supply = Supply(p)
        for tag, b, a, z, area, tm, v in supply.links:
            if tm <= a:
                continue
            prev = p.previous.get(v)
            info = (b, (a, z), area)
            if prev:
                d = p.rows[v][1] - p.rows[prev][1]
                if d > 0 and max(0, tm-d) < z:
                    e = p.advance(prev, v)
                    if e:
                        os.setdefault(e, Candidate(e)).sources.append((tag, prev, v, info))
            for m, delta in p.machine_choices(v):
                if delta < 0 and max(0, tm+delta) < z:
                    e = ("MS", *v, m)
                    ms.setdefault(e, Candidate(e)).sources.append((tag, None, v, info))
        for e, candidate in ms.items():
            candidate.prediction = supply.score(e)
    else:
        raise ValueError("无效种群")
    return os, ms


def queues(p, side, rng):
    ordered = []
    for pool in neighborhoods(p, side):
        items = list(pool.values())
        rng.shuffle(items)
        # 从尾部弹出，平分与后备沿用洗牌顺序的均匀分布。
        if side == 1 and ordered:
            items.sort(key=lambda c: c.priority)
        ordered.append(items)
    return ordered


class Evaluator:
    def __init__(self, operations, buffers, rng, limit):
        if not operations:
            raise ValueError("缺少工件")
        for b, spec in buffers.items():
            cap = spec["capacity"]
            if type(cap) is not int or cap < 1:
                raise ValueError(f"{b} 容量必须为正整数")
            low = max(1, (cap+2)//3)
            if spec.get("low_wip", low) != low:
                raise ValueError(f"{b} 容量或 low_wip 与冻结定义不符")
        for j, seq in operations.items():
            if not seq:
                raise ValueError(f"{j} 无工序")
            for i, spec in enumerate(seq):
                if not spec["machines"] or any(type(t) is not int or t <= 0 for t in spec["machines"].values()):
                    raise ValueError(f"非法加工时间 {j},{i}")
                for field_name in ("buffer_in", "buffer_out"):
                    b = spec.get(field_name)
                    if b is not None and b not in buffers:
                        raise ValueError(f"未知缓冲区 {b} 工序 {j},{i}")
                if i and (not spec.get("buffer_in") or spec["buffer_in"] != seq[i-1].get("buffer_out")):
                    raise ValueError(f"工艺缓冲关系不完整 {j},{i}")
        self.ops, self.buffers = operations, buffers
        self.instance = fingerprint([operations, buffers])
        self.enc = Encoder(operations, rng)
        self.index = self.enc.ms_index_order
        self.positions = {v: i for i, v in enumerate(self.index)}
        self.decoder = StageBufferWIPScheduler(operations, buffers, require_ms=True)
        self.limit, self.fe, self.decodes, self.failures = limit, 0, 0, 0

    def random_key(self):
        return tuple(self.enc.generate_random_os()), tuple(self.enc.generate_random_ms())

    def evaluate(self, key, origin):
        if self.fe >= self.limit:
            raise RuntimeError("已达到全局 FE 上限")
        self.fe += 1
        try:
            order, machines = key
            ms = self.enc.build_ms_map(machines)
            self.decodes += 1
            m, schedule, buffers, tr = self.decoder.decode(list(order), ms, return_provenance=True)
            stats = self.decoder.analyze(schedule, buffers, m)["shortage"]
            return Individual(key, (m, stats["total_shortage_area"]),
                              Record(self.instance, tr, stats), origin)
        except Exception as exc:
            self.failures += 1
            raise ValueError(f"实例 {self.instance} FE={self.fe} {origin} {fingerprint(key)}: {exc}") from exc

    def resources(self, x):
        if x.record.instance != self.instance or x.record.policy != "P1":
            raise ValueError("评价记录与当前实例或策略不一致")
        return Resources(x, self.ops, self.buffers, self.index)


# 多目标排序：每次只返回本次参与排序的槽位数据，不修改共享个体。
def distances(pop, layer, rng=None):
    result = dict.fromkeys(layer, math.inf if len(layer) <= 2 else 0.0)
    for axis in range(2):
        order = list(layer)
        if rng is not None:
            rng.shuffle(order)
        order.sort(key=lambda i: pop[i].objectives[axis])
        values = [pop[i].objectives[axis] for i in order]
        span = values[-1] - values[0]
        if span:
            result[order[0]] = result[order[-1]] = math.inf
            for j in range(1, len(order)-1):
                result[order[j]] += (values[j+1]-values[j-1])/span
    return result


def ranking(pop, rng):
    ranks = {}
    for rank, layer in enumerate(fronts(pop)):
        for i, distance in distances(pop, layer, rng).items():
            ranks[i] = (rank, distance)
    return ranks


def tournament(pop, ranks, rng, preference=None):
    def priority(i):
        rank, dist = ranks[i]
        return rank, pop[i].objectives[preference] if preference is not None else 0, -dist
    # 无放回的槽位顺序已随机化，完全平局选第一个。
    return pop[min(rng.sample(range(len(pop)), 2), key=priority)]


def crossover(first, second, jobs, rng):
    """POX 两子代使用同一保留组，UX 用与工件组独立的互补掩码。"""
    group = set(rng.sample(jobs, rng.randrange(1, len(jobs)))) if len(jobs) > 1 else set(jobs)

    def pox(left, right):
        fill = (v for v in right if v[0] not in group)
        return tuple(v if v[0] in group else next(fill) for v in left)

    a, b = [], []
    for m, n in zip(first[1], second[1]):
        if rng.random() < 0.5:
            m, n = n, m
        a.append(m)
        b.append(n)
    return (pox(first[0], second[0]), tuple(a)), (pox(second[0], first[0]), tuple(b))


def insert(order, ops, rng):
    pos = {v: i for i, v in enumerate(order)}
    choices = []
    for k, (j, i) in enumerate(order):
        lo = pos[j, i-1]+1 if i else 0
        hi = pos[j, i+1]-1 if i+1 < len(ops[j]) else len(order)-1
        if lo < hi:
            choices.append((k, lo, hi))
    if choices:
        k, lo, hi = rng.choice(choices)
        dest = rng.randrange(lo, hi)
        seq = list(order)
        seq.insert(dest + int(dest >= k), seq.pop(k))
        return tuple(seq)
    return None


def mutate(key, ev, rng):
    os, ms = key
    direction = rng.randrange(2)
    for mode in (direction, 1-direction):
        if mode == 0:
            seq = insert(os, ev.ops, rng)
            if seq:
                return (seq, ms), "OS"
        else:
            indices = [k for k, (j, i) in enumerate(ev.index) if len(ev.ops[j][i]["machines"]) > 1]
            if indices:
                chosen = list(ms)
                for k in rng.sample(indices, min(2, len(indices))):
                    j, i = ev.index[k]
                    chosen[k] = rng.choice([m for m in ev.ops[j][i]["machines"] if m != ms[k]])
                return (os, tuple(chosen)), "MS"
    return key, "none"


def promising(parents, children, limit, rng):
    if not limit:
        return []
    merged = parents + children
    seen, selected = set(), []
    for layer in fronts(merged):
        unique = []
        for i in layer:
            x = merged[i]
            if x.key not in seen:
                seen.add(x.key)
                unique.append(x)
        rng.shuffle(unique)
        selected.extend(unique[:limit-len(selected)])
        if len(selected) == limit:
            break
    return selected


def acceptance(current, neighbor, side):
    if dominates(neighbor, current):
        return "dominance"
    if neighbor.objectives[side] < current.objectives[side]:
        return "trade"
    return "rejected"


def unique_competitors(pop):
    """仅用于环境选择。按 P、Q、L 的输入顺序保留首次出现的完整编码。"""
    first = {}
    for x in pop:
        previous = first.setdefault(x.key, x)
        if previous.objectives != x.objectives:
            raise ValueError(f"同一编码目标不一致 {previous.origin} {previous.objectives} "
                             f"与 {x.origin} {x.objectives}")
    return list(first.values())


def environmental(pop, capacity, rng):
    survivors = []
    for layer in fronts(pop):
        slots = capacity-len(survivors)
        if len(layer) > slots:
            d = distances(pop, layer, rng)
            rng.shuffle(layer)
            layer.sort(key=d.get, reverse=True)
        survivors.extend(pop[i] for i in layer[:slots])
        if len(survivors) == capacity:
            break
    return survivors


def archive(old, candidates, capacity):
    """原生有界档案。按双目标字典序扫描第一层，保留同目标全部代表直到去重。"""
    groups = defaultdict(list)
    for x in old + candidates:
        groups[x.objectives].append(x)
    keep, best = [], math.inf
    old_keys = {x.key for x in old}
    for point in sorted(groups):
        if point[1] < best:
            best = point[1]
            unique = {x.key: x for x in reversed(groups[point])}
            keep.append(min(unique.values(), key=lambda x: (x.key not in old_keys, x.key)))
    while len(keep) > capacity:
        d = distances(keep, range(len(keep)))
        keep.pop(min(d, key=lambda i: (d[i], keep[i].objectives)))
    return keep


def contribution(old, updated, generated):
    new = {x.objectives for x in updated} - {x.objectives for x in old}
    return [len(new.intersection(x.objectives for x in group)) for group in generated]


def reconstruct(pop, shared, side, rng):
    existing = {x.key for x in pop}
    possible = [x for x in shared if x.key not in existing]
    possible.sort(key=lambda x: (x.objectives[side], x.objectives[1-side]))
    incoming = possible[:len(pop)//2]
    stats = dict(replaced=len(incoming), duplicates=len(shared)-len(possible),
                 incoming=[(x.origin, x.objectives, fingerprint(x.key)) for x in incoming])
    if not incoming:
        return pop, stats
    return environmental(pop, len(pop)-len(incoming), rng) + incoming, stats


def archive_info(shared):
    return dict(size=len(shared), points=[x.objectives for x in shared],
                distinct=len({x.objectives for x in shared}),
                extremes=[min(x.objectives[i] for x in shared) for i in (0, 1)])


def counters(side, names=None):
    if names is None:
        names = NAMES[side]
    return dict(children=0, pairs=0, crossovers=0, mutations=dict(OS=0, MS=0, none=0),
                candidates=0, checked=0, unchecked_slots=0, unchecked_fe=0,
                rejected_parent=0, rejected_child=0, direct_copies=0,
                accepted_crossed=0, accepted_mutated=0,
                local_sources=dict(parent=0, child=0, both=0), local_objects=0,
                duplicate_slots=0, selected=0, exhausted=0, interrupted=0, local_fe=0,
                neighborhoods={n: dict(candidates=0, evaluations=0, updates=0,
                                       dominance=0, trade=0, rejected=0) for n in names})


class Memetic:
    """单实例、单种子状态。两个种群的槽位元数据完全独立。"""
    version = VERSION
    extra_sources = ()
    labels = "MS"
    first_preferences = (0, 1)
    local_names = NAMES

    def __init__(self, operations, buffers, config: Config = Config(), *, FE_max, seed, instance="anonymous"):
        if type(FE_max) is not int or FE_max < 2*config.N or type(seed) is not int:
            raise ValueError("FE_max 须为不小于 2N 的整数，seed 须为整数")
        self.cfg, self.seed, self.instance = config, seed, instance
        self.rng = random.Random(seed)
        self.ev = Evaluator(operations, buffers, self.rng, FE_max)
        self.jobs = list(operations)
        # 总种群规模固定为 2N，档案容量始终取原配置 N。
        self.population_size = 2*config.N // len(self.labels)
        self.pop = [[] for _ in self.labels]
        self.ranks = [{} for _ in self.labels]
        self.shared, self.stale, self.log = [], [0]*len(self.labels), []

        self.initialization = {}

    def check_population(self, i):
        distinct = len({x.key for x in self.pop[i]})
        if len(self.pop[i]) != self.population_size or distinct != self.population_size:
            raise RuntimeError(f"{self.instance} {self.labels[i]} 种群规模或编码唯一性异常 "
                               f"size={len(self.pop[i])}, unique={distinct}, N={self.population_size}")
        return distinct

    def initialize(self):
        for i, side in enumerate(self.labels):
            seen = set()
            pop = self.pop[i] = []
            for attempt in range(1, 100*self.population_size + 1):
                key = self.ev.random_key()
                if key in seen:
                    continue
                pop.append(self.ev.evaluate(key, f"init:{side}:{len(pop)}"))
                seen.add(key)
                if len(pop) == self.population_size:
                    break
            else:
                raise RuntimeError(f"{self.instance} {side} 初始化达到 {attempt} 次尝试上限，"
                                   f"仅获得 {len(pop)}/{self.population_size} 个不同编码")
            self.initialization[side] = dict(attempts=attempt, rejected=attempt-len(pop),
                                             evaluated=len(pop))
            self.ranks[i] = ranking(pop, self.rng)
        self.shared = archive([], [x for pop in self.pop for x in pop], self.cfg.N)

    def offspring(self, i, stats, generation):
        # 两个索引仅在本侧本代有效。重复候选不进入评价器，也不改变遗传概率。
        parents = {x.key for x in self.pop[i]}
        accepted = set()
        children = []
        n = self.population_size
        while len(children) < n and self.ev.fe < self.ev.limit and stats["pairs"] < 10*n:
            pair = [tournament(self.pop[i], self.ranks[i], self.rng, pref).key
                    for pref in (self.first_preferences[i], None)]
            stats["pairs"] += 1
            crossed = self.rng.random() < self.cfg.p_c
            if crossed:
                pair = crossover(*pair, self.jobs, self.rng)
                stats["crossovers"] += 1
            stats["candidates"] += 2
            for key in pair:
                # 未使用的第二个槽位不抽取变异随机数。两种边界同时到达时优先记满额。
                if len(children) == n or self.ev.fe == self.ev.limit:
                    stats["unchecked_slots" if len(children) == n else "unchecked_fe"] += 1
                    break
                stats["checked"] += 1
                mutated = self.rng.random() < self.cfg.p_m
                if mutated:
                    key, kind = mutate(key, self.ev, self.rng)
                    stats["mutations"][kind] += 1
                elif not crossed:
                    stats["direct_copies"] += 1
                if key in parents:
                    stats["rejected_parent"] += 1
                    continue
                if key in accepted:
                    stats["rejected_child"] += 1
                    continue
                children.append(self.ev.evaluate(key, f"{generation}:{self.labels[i]}:Q:{len(children)}"))
                accepted.add(key)
                stats["accepted_crossed"] += crossed
                stats["accepted_mutated"] += mutated

        count = len(children)
        stats["children"] = count
        stats["offspring_stop"] = ("full" if count == n else
                                   "fe_limit" if self.ev.fe == self.ev.limit else "pair_limit")
        stats["pair_limit_hits"] = int(stats["offspring_stop"] == "pair_limit")
        # 无分母时比例无定义，原始计数保留以便跨代加权汇总。
        stats["crossover_rate"] = stats["crossovers"]/stats["pairs"] if stats["pairs"] else None
        stats["mutation_rate"] = sum(stats["mutations"].values())/stats["checked"] if stats["checked"] else None
        stats["accepted_crossover_rate"] = stats["accepted_crossed"]/count if count else None
        stats["accepted_mutation_rate"] = stats["accepted_mutated"]/count if count else None
        return children

    def local_queues(self, center, direction):
        return queues(self.ev.resources(center), direction, self.rng)

    def local(self, center, i, stats, generation):
        """i 表示本次精修的目标方向，0 为 Makespan，1 为 Shortage。"""
        direction = self.rng.randrange(2)
        tried, neighbors, pending = {center.key}, [], None
        while len(neighbors) < self.cfg.B_LS:
            if self.ev.fe == self.ev.limit:
                stats["interrupted"] += 1
                return neighbors, False
            if pending is None:
                pending = self.local_queues(center, i)
                for name, queue in zip(self.local_names[i], pending):
                    stats["neighborhoods"][name]["candidates"] += len(queue)
            key = None
            for mode in (direction, 1-direction):
                while pending[mode]:
                    candidate = pending[mode].pop()
                    proposal = candidate.apply(center.key, self.ev.positions)
                    if proposal not in tried:
                        key = proposal
                        break
                if key is not None:
                    break
            if key is None:
                stats["exhausted"] += 1
                break
            name = self.local_names[i][mode]
            hist = stats["neighborhoods"][name]
            tried.add(key)
            x = self.ev.evaluate(key, f"{generation}:{'MS'[i]}:{name}:{stats['local_fe']}")
            neighbors.append(x)
            stats["local_fe"] += 1
            hist["evaluations"] += 1
            reason = acceptance(center, x, i)
            hist[reason] += 1
            if reason != "rejected":
                hist["updates"] += 1
                center, pending = x, None
            direction = 1-mode
        return neighbors, True

    def search_counters(self, i):
        return counters(i, self.local_names[i])

    def local_plan(self, i, children, stats):
        focus = promising(self.pop[i], children, self.cfg.local_count, self.rng)
        return [(x, i) for x in focus]

    def search(self, i, generation):
        start = self.ev.fe
        stats = self.search_counters(i)
        pop = self.pop[i]
        children = self.offspring(i, stats, generation)
        focus = self.local_plan(i, children, stats)
        pk, ck = {x.key for x in pop}, {x.key for x in children}
        stats["duplicate_slots"] = len(pop)+len(children)-len(pk | ck)
        stats["selected"] = len(focus)
        generated = list(children)
        # 配对上限只结束繁殖，本侧仍执行精修与环境选择。
        complete = stats["offspring_stop"] != "fe_limit"
        for x, direction in focus:
            if self.ev.fe == self.ev.limit:
                complete = False
                break
            source = "both" if x.key in pk & ck else ("parent" if x.key in pk else "child")
            stats["local_sources"][source] += 1
            stats["local_objects"] += 1
            neighbors, finished = self.local(x, direction, stats, generation)
            generated.extend(neighbors)
            if not finished:
                complete = False
                break
        # 去重仅影响环境选择，generated 原样交给共享档案及贡献统计。
        merged = pop + generated
        competitors = unique_competitors(merged)
        self.pop[i] = environmental(competitors, self.population_size, self.rng)
        self.ranks[i] = ranking(self.pop[i], self.rng)
        stats.update(complete=complete, fe=self.ev.fe-start, environmental_input=len(merged),
                     environmental_unique=len(competitors), environmental_removed=len(merged)-len(competitors),
                     population_unique=self.check_population(i))
        return generated, stats

    def cooperate(self, contributions):
        changes = {}
        for i, q in enumerate(contributions):
            self.stale[i] = 0 if q else self.stale[i]+1
            if self.stale[i] >= self.cfg.T_stag:
                self.pop[i], changes["MS"[i]] = reconstruct(self.pop[i], self.shared, i, self.rng)
                changes["MS"[i]]["population_unique"] = self.check_population(i)
                self.ranks[i] = ranking(self.pop[i], self.rng)
                self.stale[i] = 0
        return changes

    def run(self):
        if self.ev.fe:
            raise RuntimeError("每个实例与种子须使用独立的新运行状态")
        start = perf_counter()
        self.initialize()
        initial = archive_info(self.shared)
        while self.ev.fe < self.ev.limit:
            generation = len(self.log)+1
            order = range(len(self.labels))
            if generation % 2 == 0:
                order = order[::-1]
            old, generated = self.shared, [[] for _ in self.labels]
            row = dict(generation=generation, order="".join(self.labels[i] for i in order),
                       start=self.ev.fe, before=archive_info(old), stale_before=self.stale[:])
            for i in order:
                if self.ev.fe == self.ev.limit:
                    break
                generated[i], row[self.labels[i]] = self.search(i, generation)
            if self.ev.fe == row["start"]:
                raise RuntimeError(f"{self.instance} seed={self.seed} 第 {generation} 代零 FE 进展，"
                                   f"繁殖和局部搜索均无评价，FE={self.ev.fe}/{self.ev.limit}")
            self.shared = archive(old, [x for group in generated for x in group], self.cfg.N)
            q = contribution(old, self.shared, generated)
            complete = all(row.get(s, {}).get("complete", False) for s in self.labels)
            # 末代仍联合更新并报告贡献，但 FE 耗尽时不再推进停滞或重构。
            if self.ev.fe < self.ev.limit and not complete:
                raise RuntimeError("未达到 FE 上限时出现不完整代")
            changes = self.cooperate(q) if self.ev.fe < self.ev.limit else {}
            row.update(end=self.ev.fe, fe=self.ev.fe-row["start"], complete=complete,
                       after=archive_info(self.shared), archive_input=len(old)+sum(map(len, generated)),
                       contributions=q, stale_after=self.stale[:], reconstruction=changes)
            self.log.append(row)
        paths = [Path(f) for f in (__file__, encoder.__file__, decoder.__file__, comparison_common.__file__)]
        paths.extend(Path(f) for f in self.extra_sources)
        return dict(version=self.version, policy="P1", instance=self.instance, instance_hash=self.ev.instance,
                    sources={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
                    seed=self.seed, config=asdict(self.cfg), FE_max=self.ev.limit, fe=self.ev.fe,
                    decodes=self.ev.decodes, cache_hits=0, failures=self.ev.failures,
                    initial_fe=2*self.cfg.N, initialization=self.initialization, initial=initial, generations=self.log,
                    complete_generations=sum(r["complete"] for r in self.log),
                    reconstruction_counts={s: sum(s in r["reconstruction"] for r in self.log) for s in self.labels},
                    final_population_points={s: [x.objectives for x in pop]
                                             for s, pop in zip(self.labels, self.pop)},
                    final_archive=[x.export() for x in self.shared], runtime=perf_counter()-start)


def run_memetic(operations, buffers, config: Config = Config(), *, FE_max, seed, instance="anonymous"):
    """返回带完整原生档案及代末轨迹的可 JSON 序列化结果。"""
    return Memetic(operations, buffers, config, FE_max=FE_max, seed=seed, instance=instance).run()
