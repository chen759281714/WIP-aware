import unittest

from src.solution.decoder import StageBufferWIPScheduler
from .states import event_area, machine_states, thresholds


def fixture(upstream, downstream):
    ops = {str(j): [{"machines": {"U": pt}, "buffer_out": "B"},
                    {"machines": {"D": downstream}, "buffer_in": "B"}]
           for j, pt in enumerate(upstream)}
    buffers = {"B": {"capacity": 1}}
    os = [(j, k) for j in ops for k in range(2)]
    ms = {(j, k): ("U", "D")[k] for j, k in os}
    dec = StageBufferWIPScheduler(ops, buffers)
    m, schedule, trace = dec.decode(os, ms)
    area = event_area(ops, buffers, trace, m)["B"]["area"]
    states, timeline = machine_states(ops, buffers, schedule, trace, m)
    assert area[1] == dec.analyze(schedule, trace, m)["shortage"]["total_shortage_area"]
    return area, states, timeline


class StateTests(unittest.TestCase):
    def test_continuous_and_blocking(self):
        area, states, timeline = fixture([1, 2, 2], 5)
        self.assertEqual(area, [2, 2, 2])
        self.assertEqual(timeline["D"], [(0, 1, "supply"), (1, 16, "processing")])
        self.assertEqual(states["blocking"], 1)

    def test_initial_wait(self):
        area, states, _ = fixture([5], 1)
        self.assertEqual(area, [0, 0, 0])
        self.assertEqual(states["supply"], 5)
        self.assertEqual(states["supply_after_first"], 0)

    def test_internal_supply(self):
        _, states, timeline = fixture([1, 6], 1)
        self.assertIn((2, 7, "supply"), timeline["D"])
        self.assertEqual(states["supply_after_first"], 5)
        self.assertEqual(states["supply_events"], 2)

    def test_rounding(self):
        self.assertEqual(thresholds(4), (1, 2, 2))
        self.assertEqual(thresholds(6), (2, 2, 3))

    def test_missing_readiness(self):
        ops = {"A": [{"machines": {"D": 1}, "buffer_in": "B"}]}
        schedule = [dict(job="A", op=0, machine="D", start=3, end=4, release=4)]
        states, _ = machine_states(ops, {"B": {}}, schedule, {"B": []}, 4)
        self.assertEqual(states["unknown"], 3)
        self.assertEqual(states["supply"], 0)
