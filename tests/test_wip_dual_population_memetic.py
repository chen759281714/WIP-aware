"""V1.1 的 T01–T32。历史基线只用于回归，不参与搜索。"""
import gzip
import json
import importlib
import io
import random
import unittest
from collections import Counter
from contextlib import redirect_stdout
from unittest.mock import patch, Mock

from src.algorithms import wip_dual_population_memetic as m
from research.memetic_v1_validation import regression, smoke


def engine(limit=70, seed=5, cfg=None):
    return m.Memetic(*smoke.small(), cfg or m.Config(4, .9, .3, .25, 4, 1),
                     FE_max=limit, seed=seed)


def point(code, a, b):
    return m.Individual((((code, 0),), ('m',)), (a, b), None, code)


def fifo(a=4, capacity=1):
    times = {'H': 1, 'F': 2, 'B': 3, 'A': a}
    ops = {j: [dict(machines={j: t}, buffer_out='b', buffer_in=None),
               dict(machines={'z': 9 if j == 'H' else 1}, buffer_in='b', buffer_out=None)]
           for j, t in times.items()}
    ev = m.Evaluator(ops, {'b': dict(capacity=capacity)}, random.Random(0), 1)
    order = tuple((j, i) for i in (0, 1) for j in ('H', 'F', 'A', 'B'))
    key = order, tuple(j if i == 0 else 'z' for j, i in ev.index)
    return ev.resources(ev.evaluate(key, 'fifo'))


def frozen():
    path = regression.R/'wip_decision_controllability_stage_b/records/WIPHFSP_S1_P1_B1_M_P1.json.gz'
    with gzip.open(path) as f:
        data = json.load(f)['fixture']
    ev = m.Evaluator(data['operations'], data['buffers'], random.Random(1), 1)
    ms = {(j, i): z for j, i, z in data['MS']}
    key = tuple(map(tuple, data['OS'])), tuple(ms[v] for v in ev.index)
    return ev.resources(ev.evaluate(key, 'fixture'))


class Acceptance(unittest.TestCase):
    def setUp(self):
        self.r = random.Random(7)

    def test_T01_encoding(self):
        ev = engine().ev
        os, ms = ev.random_key()
        ev.evaluate((os, ms), 'good')
        for key in [(os[1:], ms), (os[::-1], ms), (os[:-1]+os[:1], ms),
                    (os, ms[:-1]), (os, ('?',)+ms[1:])]:
            with self.assertRaisesRegex(ValueError, 'invalid'):
                ev.evaluate(key, 'invalid')
        self.assertEqual(ev.failures, 5)
        with self.assertRaises(ValueError):
            ev.decoder.decode(list(os))
        for k, value in enumerate((3, 1.5, -1, float('nan'), 0, False)):
            values = [4, 1, 1, 1, 1, 1]
            values[k] = value
            with self.assertRaises(ValueError):
                m.Config(*values)

    def test_T02_capacity(self):
        p = fifo()
        self.assertEqual(p.rows['B', 0][2:], (3, 10))
        self.assertEqual(p.unblock['B', 0], ('F', 1))
        self.assertTrue(all(0 <= e['level_after'] <= 1 for e in p.logs['b']))

    def test_T03_same_tick(self):
        p = fifo(10)
        self.assertEqual([(e['action'], e['job']) for e in p.logs['b'] if e['time'] == 10],
                         [('take', 'F'), ('put', 'B')])
        self.assertLess(p.ids['A', 0]['complete'], p.ids['F', 1]['start'])
        self.assertLess(p.ids['F', 1]['start'], p.ids['B', 0]['release'])
        for v, take in p.takes.items():
            puts = [e for e in p.logs['b'] if e['action'] == 'put' and e['job'] == v[0]]
            self.assertLess(puts[0]['event_id'], take['event_id'])

    def test_T04_fifo_not_take_policy(self):
        self.assertEqual(fifo().rows['B', 0][-1], 10)
        self.assertEqual(fifo(3).rows['A', 0][-1], 10)
        p = fifo(capacity=4)
        self.assertTrue(all(c == r for _, _, c, r in p.rows.values()))
        self.assertLess(p.rows['A', 1][1], p.rows['B', 1][1])

    def test_dispatch_index_and_fifo_reuse(self):
        # 同一实例反复切换 OS/MS、事件开关。每个派工点（包括失败）
        # 与公共扫描在当前真实 FIFO 状态下的选择逐次比较。
        ops, buffers = smoke.small()
        dec = m.StageBufferWIPScheduler(ops, buffers)
        select = dec._select_startable
        calls = []

        def checked(**state):
            choice = select(**state)
            expected = dec._scan_startable(**state)
            self.assertEqual(choice, expected)
            calls.append(choice)
            return choice

        enc = m.Encoder(ops, random.Random(73))
        with patch.object(dec, "_select_startable", checked):
            for _ in range(8):
                order = enc.generate_random_os()
                ms = enc.build_ms_map(enc.generate_random_ms())
                result = dec.decode(order, ms, True)
                self.assertEqual(result[:3], dec.decode(order, ms))
                self.assertIsNone(calls[-1])
        self.assertEqual(sum(x is not None for x in calls), 16 * 8)

    def test_T05_frozen(self):
        with redirect_stdout(io.StringIO()):
            result = regression.run()
        self.assertEqual(len(result['parents']), 18)
        self.assertEqual(result['totals']['dispatch'], 8640)

    def test_T06_shortage_window(self):
        ops, _ = smoke.small()
        for initial, events, expected in [
            ([], [(0, 0, 'init', None)], 0),
            ([], [(0, 0, 'init', None), (4, 1, 'put', 'A'), (4, 2, 'put', 'B'),
                  (5, 1, 'take', 'A'), (8, 0, 'take', 'B')], 7),
            (['A'], [(0, 1, 'init', None), (4, 0, 'take', 'A')], 4)]:
            buf = {'b': dict(capacity=4, init_content=initial)}
            stats = m.StageBufferWIPScheduler(ops, buf).analyze([], {'b': events}, 12)['shortage']
            self.assertEqual(stats['per_buffer_shortage_area']['b'], expected)
            self.assertEqual(stats['per_buffer_active_start']['b'], 0 if initial else 2)

    def test_T07_graph(self):
        p = fifo()
        g = m.TemporalGraph(p)
        self.assertEqual(len(p.events), 3*len(p.rows))
        self.assertEqual({k for a, b, k in g.edges},
                         {'processing', 'completion_release', 'wip', 'machine', 'unblocking'})
        self.assertGreater(g.added, 0)
        self.assertTrue(all(t >= 0 for t in g.slack.values()))

    def test_T08_critical(self):
        ops = {j: [dict(machines={j: 2}, buffer_in=None, buffer_out=None)] for j in 'ab'}
        ev = m.Evaluator(ops, {}, self.r, 1)
        g = m.TemporalGraph(ev.resources(ev.evaluate(ev.random_key(), 'ties')))
        self.assertEqual(len(g.roots), 2)
        self.assertEqual(len(g.nodes), 6)
        g = m.TemporalGraph(frozen())
        self.assertTrue(all(g.slack[e] == 0 for e in g.arcs))
        self.assertTrue(g.starts - g.processing)
        self.assertTrue(any(k == 'unblocking' for a, b, k in g.arcs))

    def test_T09_advance(self):
        p = fifo()
        self.assertIsNone(p.advance(('H', 1), ('F', 1)))
        p = frozen()
        for e, c in m.neighborhoods(p, 0)[0].items():
            a = c.sources[0]['winner']
            v = c.sources[0]['op']
            os, ms = c.apply((p.order, tuple(p.ms.values())), {})
            self.assertEqual(ms, tuple(p.ms.values()))
            self.assertEqual(min((u[0] for u in p.dispatch()[a]), key=os.index), v)
            if v[1]:
                self.assertLess(os.index((v[0], v[1]-1)), os.index(v))

    def test_T10_os_sources(self):
        p = frozen()
        pool = m.neighborhoods(p, 0)[0]
        tags = [c.sources[0] for c in pool.values()]
        self.assertTrue(any(t['B'] and not t['A'] for t in tags))
        self.assertTrue(any(t['B'] and t['A'] for t in tags))
        self.assertGreater(max(Counter(t['op'] for t in tags if t['A']).values()), 1)

    def test_T11_ms_sources(self):
        p = frozen()
        tags = [c.sources[0] for c in m.neighborhoods(p, 0)[1].values()]
        self.assertTrue(any(t['A'] and not t['B'] for t in tags))
        self.assertTrue(any(t['B'] and t['delta'] >= 0 for t in tags))
        for t in tags:
            if t['B']:
                self.assertLess(t['site'][0], p.rows[t['op']][1])
        p = fifo()
        self.assertIsNone(m.sites(p)[1](('F', 1), 'B', 2*p.ids['B', 0]['complete']))

    def test_T12_gaps(self):
        p = fifo()
        p.low['b'] = 2
        p.logs['b'] = [dict(time=t, level_after=w, action='init') for t, w in
                       [(0, 0), (2, 2), (2, 1), (4, 2), (6, 0)]]
        supply = m.Supply(p)
        self.assertEqual(supply.gaps['b:0'], [(1, 2, 0), (2, 4, 1)])
        self.assertEqual(len(supply.gaps), 2)

    def test_T13_direct_supply(self):
        p = frozen()
        os = m.neighborhoods(p, 1)[0]
        self.assertTrue(os)
        for c in os.values():
            self.assertFalse(c.prediction)
            for tag, u, v, (b, (lo, hi), area) in c.sources:
                self.assertEqual(p.previous[v], u)
                self.assertEqual(c.edit, p.advance(u, v))
                r = p.rows[v][3]
                self.assertGreater(min(hi, r), max(lo, r-p.rows[v][1]+p.rows[u][1]))

    def test_T14_s2_backups(self):
        p = frozen()
        pool = m.neighborhoods(p, 1)[1]
        q = m.queues(p, 1, self.r)[1]
        self.assertEqual({x.edit for x in q}, set(pool))
        self.assertTrue(any(not x.prediction['reliable'] for x in q))
        self.assertEqual([x.priority for x in q], sorted(x.priority for x in q))
        for x in q:
            _, j, i, z = x.edit
            self.assertLess(dict(p.machine_choices((j, i)))[z], 0)
        for ok, score in [(False, 9), (True, 0), (True, -1)]:
            self.assertEqual(m.Candidate((), prediction=dict(reliable=ok, S2=score)).priority, 0)

    def test_T15_independent_init(self):
        h = engine()
        h.initialize()
        self.assertEqual(h.ev.fe, 8)
        self.assertEqual([len(p) for p in h.pop], [4, 4])
        self.assertNotEqual(*[[x.key for x in p] for p in h.pop])
        self.assertLessEqual(len(h.shared), 4)
        self.assertFalse(any(m.dominates(x, y) for x in sum(h.pop, []) for y in h.shared))

    def test_T16_asymmetric(self):
        a, b = pop = [point('a', 1, 6), point('b', 2, 2)]
        self.assertIs(m.tournament(pop, [(1, 5), (0, 0)], self.r, 0), b)
        ranks = [(0, 1), (0, 4)]
        self.assertIs(m.tournament(pop, ranks, self.r, 0), a)
        self.assertIs(m.tournament(pop, ranks, self.r, 1), b)
        self.assertIs(m.tournament(pop, ranks, self.r), b)
        self.assertIs(*[m.tournament(pop, [(0, 1)]*2, random.Random(7)) for _ in range(2)])

    def test_T17_pox_ux(self):
        ev = engine().ev
        a = tuple((j, i) for i in range(2) for j in 'ABCD'), ('m', 'z')*4
        b = tuple((j, i) for i in range(2) for j in 'DCBA'), ('n', 'z')*4
        rng = Mock()
        rng.sample.return_value = ['A']
        rng.random.side_effect = [.1, .2, .8, .4]*2
        p, q = m.crossover(a, b, list(ev.ops), rng)
        for x, letters in [(p, 'ADCB'), (q, 'BCDA')]:
            self.assertEqual(''.join(j for j, i in x[0]), letters*2)
            ev.enc.validate_os(list(x[0]))
            ev.enc.build_ms_map(x[1])
        self.assertEqual(p[1][::2], ('n', 'm')*2)
        for i in range(8):
            self.assertCountEqual([p[1][i], q[1][i]], [a[1][i], b[1][i]])
        single = (('j', 0),)
        x, y = m.crossover((single, ('a',)), (single, ('b',)), ['j'], random.Random(1))
        self.assertEqual((x, y), ((single, ('b',)), (single, ('a',))))

    def test_T18_insert_and_reassign(self):
        ev = engine().ev
        seq = tuple(ev.index)
        for k, slot, dest in [(1, 4, 5), (4, 0, 0)]:
            rng = Mock()
            rng.choice.side_effect = lambda options: next(o for o in options if o[0] == k)
            rng.randrange.return_value = slot
            new = m.insert(seq, ev.ops, rng)
            self.assertEqual(new[dest], seq[k])
            ev.enc.validate_os(list(new))
            self.assertEqual([v for v in new if v != seq[k]], [v for v in seq if v != seq[k]])
        for n in (4, 2, 1, 0):
            ops, buf = smoke.small()
            for j in list(ops)[n:]:
                del ops[j][0]['machines']['n']
            ev = m.Evaluator(ops, buf, self.r, 2)
            key = ev.random_key()
            new, kind = m.mutate(key, ev, random.Random(0))
            self.assertEqual(kind, 'MS' if n else 'OS')
            self.assertEqual(sum(a != b for a, b in zip(key[1], new[1])), min(2, n))
            ev.evaluate(new, 'mutation')
        ev = m.Evaluator({'x': [dict(machines={'m': 2})]}, {}, self.r, 1)
        key = ev.random_key()
        self.assertEqual(m.mutate(key, ev, self.r), (key, 'none'))

    def test_initial_duplicates_are_local_and_free(self):
        h = engine()
        keys = [h.ev.random_key() for _ in range(4)]
        self.assertEqual(len(set(keys)), 4)
        with patch.object(h.ev, 'random_key', side_effect=([keys[0]] + keys)*2):
            h.initialize()
        self.assertEqual(h.ev.fe, 8)
        self.assertEqual(h.ev.decodes, 8)
        for i, side in enumerate("MS"):
            self.assertEqual([x.key for x in h.pop[i]], keys)
            self.assertEqual(h.initialization[side], dict(attempts=5, rejected=1, evaluated=4))

    def test_initial_space_exhausted(self):
        h = engine()
        with patch.object(h.ev, 'random_key', return_value=h.ev.random_key()) as key:
            with self.assertRaisesRegex(RuntimeError, '初始化.*400.*1/4'):
                h.initialize()
        self.assertEqual((key.call_count, h.ev.fe), (400, 1))

    def test_T19_genetic_slots(self):
        # 无遗传操作且禁用精修时，两个种群各尝试 10N 次配对后报零进展。
        h = engine(16, cfg=m.Config(4, 0, 0, 0, 4, 1))
        with patch.object(m, 'crossover') as cross, patch.object(m, 'mutate') as mutate, \
             patch.object(h, 'offspring', wraps=h.offspring) as generate:
            with self.assertRaisesRegex(RuntimeError, '零 FE.*8/16'):
                h.run()
        cross.assert_not_called()
        mutate.assert_not_called()
        self.assertEqual(generate.call_count, 2)
        for call in generate.call_args_list:
            z = call.args[1]
            self.assertEqual((z['pairs'], z['direct_copies'], z['rejected_parent']), (40, 80, 80))
            self.assertEqual((z['children'], z['offspring_stop'], z['pair_limit_hits']), (0, 'pair_limit', 1))
            self.assertIsNone(z['accepted_mutation_rate'])
        self.assertEqual(h.ev.fe, 8)

    def test_pair_limit_allows_local_progress(self):
        h = engine(20, cfg=m.Config(4, 0, 0, 1, 1, 1))
        r = h.run()
        self.assertGreaterEqual(r['complete_generations'], 1)
        self.assertEqual(r['fe'], 20)
        for row in r['generations']:
            for side in 'MS':
                if side in row:
                    z = row[side]
                    self.assertEqual((z['offspring_stop'], z['children'], z['population_unique']),
                                     ('pair_limit', 0, 4))
                    self.assertEqual(z['local_fe'], z['fe'])

    def test_same_pair_and_current_generation_only(self):
        h = engine(cfg=m.Config(4, 1, 0, 0, 1, 1))
        h.initialize()
        parent = h.pop[0][0].key
        a, b, c, d = [x.key for x in h.pop[1]]
        self.assertFalse({a,b,c,d} & {x.key for x in h.pop[0]})
        h.shared = h.pop[1][:]
        stats = m.counters(0)
        with patch.object(m, 'crossover', side_effect=[(parent, parent), (a, a), (a, b), (c, d)]):
            children = h.offspring(0, stats, 1)
        self.assertEqual([x.key for x in children], [a,b,c,d])
        self.assertEqual((h.ev.fe, h.ev.decodes), (12, 12))
        self.assertEqual((stats['rejected_parent'], stats['rejected_child'], stats['checked']), (2,2,8))
        self.assertEqual((stats['offspring_stop'], stats['pairs'], stats['crossovers']), ('full',4,4))
        self.assertEqual((stats['accepted_crossover_rate'], stats['accepted_mutation_rate']), (1,0))
        # 未进入本侧 P 的上一代编码仍须重新评价。
        with patch.object(m, 'crossover', side_effect=[(a,b), (c,d)]):
            h.offspring(0, m.counters(0), 2)
        self.assertEqual(h.ev.fe, 16)

    def test_last_slot_and_last_fe(self):
        for limit, expected, reason, field in [(9,1,'fe_limit','unchecked_fe'),
                                               (20,4,'full','unchecked_slots')]:
            h = engine(limit, cfg=m.Config(4, 1, 0, 0, 1, 1))
            h.initialize()
            a,b,c,d = [x.key for x in h.pop[1]]
            stats = m.counters(0)
            with patch.object(m, 'crossover', side_effect=[(a,a), (b,c), (d,a)]):
                children = h.offspring(0, stats, 1)
            self.assertEqual((len(children), h.ev.fe, stats[field]), (expected,8+expected,1))
            self.assertEqual(stats['offspring_stop'], reason)
            self.assertEqual(stats['candidates'], stats['checked']+1)

    def test_partial_q_at_pair_limit(self):
        h = engine(cfg=m.Config(4, 1, 0, 0, 1, 1))
        h.initialize()
        k = h.pop[1][0].key
        with patch.object(m, 'crossover', return_value=(k,k)):
            generated, z = h.search(0, 1)
        self.assertEqual((len(generated),z['rejected_child'],z['fe']), (1,79,1))
        self.assertEqual((z['population_unique'], z['complete'], z['offspring_stop']), (4,True,'pair_limit'))

    def test_stable_unique_and_inconsistent_targets(self):
        a = point('a', 1, 2)
        b = point('b', 1, 2)
        c = m.Individual((a.key[0], ('other',)), a.objectives, None, 'different MS')
        self.assertEqual(m.unique_competitors([a,b,point('a',1,2),c,b]), [a,b,c])
        with self.assertRaisesRegex(ValueError, '同一编码目标不一致'):
            m.unique_competitors([a,point('a',2,1)])

    def test_local_duplicates_reach_archive_before_survivor_filtering(self):
        h = engine(10, cfg=m.Config(4, 0, 0, .5, 1, 1))
        def repeat(center, i, stats, generation):
            stats['local_fe'] += 1
            return [h.ev.evaluate(h.pop[i][0].key, 'local-copy')], True
        with patch.object(h, 'local', repeat), patch.object(m, 'archive', wraps=m.archive) as save, \
             patch.object(m, 'environmental', wraps=m.environmental) as select:
            r = h.run()
        z = r['generations'][0]['M']
        self.assertEqual((z['environmental_input'],z['environmental_unique'],z['environmental_removed']), (6,4,2))
        self.assertEqual(len(select.call_args.args[0]), 4)
        self.assertEqual([x.origin for x in save.call_args.args[1]], ['local-copy']*2)
        self.assertEqual(r['decodes'], 10)

    def test_T20_focus(self):
        a, b, c = point('a', 1, 3), point('b', 3, 1), point('c', 4, 4)
        self.assertEqual(set(m.promising([a, b], [a, c], 2, self.r)), {a, b})
        self.assertEqual(m.promising([c], [a, a], 1, self.r), [a])
        self.assertEqual({m.promising([a], [b], 1, random.Random(i))[0] for i in range(20)}, {a, b})
        self.assertEqual(m.Config(100, 0, 0, .07, 1, 1).local_count, 7)
        self.assertEqual(m.Config(6, 0, 0, .1, 1, 1).local_count, 1)

    def test_T21_alternate(self):
        h = engine()
        x = point('a', 1, 1)
        def candidate(code):
            c = Mock()
            c.apply.return_value = point(code, 2, 2).key
            return c
        def evaluate(key, origin):
            return m.Individual(key, (2, 2), None, origin)
        stats = m.counters(0)
        with patch.object(h.ev, 'resources'), patch.object(h.ev, 'evaluate', evaluate), \
             patch.object(h.rng, 'randrange', return_value=0), \
             patch.object(m, 'queues', return_value=[[candidate('b')]*2, [candidate('d'), candidate('c')]]) as q:
            ns, done = h.local(x, 0, stats, 1)
        self.assertEqual([y.origin.split(':')[2] for y in ns], ['G1-OS', 'G1-MS', 'G1-MS'])
        self.assertEqual(len(set(y.key for y in ns)), 3)
        self.assertEqual((done, stats['exhausted'], q.call_count), (True, 1, 1))

    def test_T22_centers(self):
        x = point('old', 4, 4)
        for a, b, expected in [(4, 3, 'dominance'), (3, 5, 'trade'), (5, 3, 'rejected'),
                               (4, 4, 'rejected'), (5, 6, 'rejected')]:
            self.assertEqual(m.acceptance(x, point('y', a, b), 0), expected)
            self.assertEqual(m.acceptance(x, point('y', b, a), 1), expected)
        h, y = engine(), point('new', 2, 6)
        c = Mock()
        c.apply.return_value = y.key
        with patch.object(h.ev, 'resources', side_effect=lambda z: z) as resources, \
             patch.object(h.ev, 'evaluate', return_value=y), \
             patch.object(m, 'queues', side_effect=[[[c], []], [[c], []]]):
            ns, done = h.local(x, 0, m.counters(0), 1)
        self.assertEqual([r.args[0] for r in resources.call_args_list], [x, y])
        self.assertEqual((ns, done, x.objectives), ([y], True, (4, 4)))

    def test_T23_all_submitted(self):
        h = engine(30)
        generated = []
        evaluate = h.ev.evaluate
        def collect(key, origin):
            x = evaluate(key, origin)
            generated.append(x)
            return x
        with patch.object(h.ev, 'evaluate', collect), patch.object(m, 'acceptance', return_value='rejected'), \
             patch.object(m, 'environmental', wraps=m.environmental) as select, \
             patch.object(m, 'archive', wraps=m.archive) as save:
            z = h.run()
        self.assertTrue(any('N4-S2' in x.origin or 'G1-' in x.origin for x in generated))
        submitted = [x for call in save.call_args_list[1:] for x in call.args[1]]
        self.assertCountEqual(generated[8:], submitted)
        competitors = [x for call in select.call_args_list if call.args[1] == 4 for x in call.args[0][4:]]
        self.assertCountEqual(submitted, competitors)
        self.assertGreater(len(competitors), 8)
        self.assertEqual(z['fe'], 30)

    def test_T24_environmental(self):
        a, b, c, d = [point(str(i), i, 6-i) for i in range(1, 5)]
        with patch.object(m, 'distances', wraps=m.distances) as dist:
            self.assertEqual(set(m.environmental([point('z', 9, 9), a, b, c, d], 2, self.r)), {a, d})
            self.assertEqual(dist.call_count, 1)
        self.assertEqual(m.environmental([a, a, point('z', 9, 9)], 2, self.r), [a, a])

    def test_T25_archive(self):
        points = [point(str(i), i, 7-i) for i in range(7)]
        old = point('old', 0, 7)
        with patch.object(m, 'distances', wraps=m.distances) as dist:
            kept = m.archive([old], points*2+[point('z', 10, 10)], 3)
        self.assertEqual([len(c.args[1]) for c in dist.call_args_list], [7, 6, 5, 4])
        self.assertEqual((kept[0], kept[-1]), (old, points[-1]))
        self.assertEqual(len(kept), 3)
        self.assertEqual(m.archive([], [old]*3, 4), [old])

    def test_T26_contributions(self):
        a, b, c = [point(str(i), i, 5-i) for i in range(3)]
        self.assertEqual(m.contribution([a], [a, c], [[a, b, c, c], [point('d', 2, 3)]]), [1, 1])
        self.assertEqual(m.contribution([], [a, c], [[], []]), [0, 0])

    def test_T27_stagnation(self):
        h = engine()
        h.initialize()
        h.pop[0] = [point(str(i), 4+i, 9-i) for i in range(4)]
        x = point('new', 1, 20)
        h.shared = [x, h.pop[0][-1]]
        changes = h.cooperate([0, 1])
        self.assertEqual(list(changes), ['M'])
        self.assertEqual((changes['M']['replaced'], changes['M']['duplicates']), (1, 1))
        self.assertEqual((len(h.pop[0]), h.pop[0][-1]), (4, x))
        self.assertEqual(changes['M']['population_unique'], 4)
        shared = [point(str(i), i, 50-i) for i in range(10, 15)]
        for i in range(2):
            result, stats = m.reconstruct(h.pop[0], shared, i, self.r)
            self.assertEqual(result[-2:], sorted(shared, key=lambda y: y.objectives[i])[:2])

    def test_T28_both(self):
        h = engine()
        h.initialize()
        h.pop[1] = list(h.pop[0])
        for shared in ([], h.pop[0][:1]):
            h.shared = shared
            old = list(h.pop)
            with patch.object(m, 'reconstruct', wraps=m.reconstruct) as r:
                changes = h.cooperate([0, 0])
            self.assertEqual(set(changes), {'M', 'S'})
            self.assertTrue(all(c.args[1] is shared for c in r.call_args_list))
            self.assertEqual(h.stale, [0, 0])
            self.assertEqual((h.pop, h.ev.fe), (old, 8))

    def test_T29_fe(self):
        z = engine().run()
        fe = 8
        for g in z['generations']:
            self.assertEqual(g['start'], fe)
            for i in 'MS':
                if i not in g:
                    continue
                s = g[i]
                self.assertLessEqual(s['local_fe'], 4*s['local_objects'])
                self.assertEqual(s['local_fe'], sum(x['evaluations'] for x in s['neighborhoods'].values()))
                fe += s['children']+s['local_fe']
            self.assertEqual(fe, g['end'])
        self.assertEqual((fe, z['fe'], z['decodes'], z['cache_hits']), (70, 70, 70, 0))

    def test_T30_partial(self):
        with self.assertRaises(ValueError):
            engine(7)
        interrupted = False
        for limit in (8, 9, 11, 13, 15, 17, 19, 21, 23):
            h = engine(limit)
            with patch.object(m, 'archive', wraps=m.archive) as save:
                z = h.run()
            self.assertEqual(sum(len(c.args[1]) for c in save.call_args_list), limit)
            self.assertEqual(h.ev.fe, limit)
            self.assertEqual(z['final_archive'], [x.export() for x in h.shared])
            if limit == 8:
                self.assertFalse(z['generations'])
                continue
            last = z['generations'][-1]
            self.assertFalse(last['reconstruction'])
            interrupted |= any(last.get(i, {}).get('interrupted', 0) for i in 'MS')
            if limit == 9:
                self.assertNotIn('S', last)
                self.assertFalse(last['complete'])
        self.assertTrue(interrupted)

    def test_T31_repeat(self):
        def run(seed):
            h = engine(seed=seed)
            z = h.run()
            z.pop('runtime')
            return z, [[x.key for x in group] for group in h.pop]
        self.assertEqual(run(5), run(5))
        self.assertNotEqual(run(5)[1], run(17)[1])

    def test_T32_entry_points(self):
        from experiments import run_formal_comparison as f
        from experiments import run_taguchi_tuning as tuning
        self.assertIs(tuning.mem.run_memetic, m.run_memetic)
        self.assertFalse((f.ROOT / 'experiments/taguchi_cross_round.py').exists())
        self.assertFalse(set(f.REGISTRY) & f.LEGACY_ALGORITHMS)
        for path in f.HISTORICAL_HASHES:
            self.assertFalse((f.ROOT/path).exists())
        for module, cls, *_ in f.REGISTRY.values():
            self.assertTrue(callable(getattr(importlib.import_module('src.algorithms.'+module), cls)))
        for folder in ('src', 'tests', 'experiments'):
            for path in (f.ROOT/folder).rglob('*.py'):
                self.assertNotRegex(path.read_text(), r'(?m)^\s*(?:from|import) src.algorithms.wip_graph_')
        # 全工作区保护清单另由 protect.py 对照执行前的 SHA-256 快照核验。


if __name__ == '__main__':
    unittest.main()
