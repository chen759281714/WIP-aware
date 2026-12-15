"""公共解码器事件回归。"""

import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.solution.decoder import (BufferStateEvent, DecodeProvenance, ProvenanceEvent,
                                  StageBufferWIPScheduler)
from src.solution.encoder import Encoder


def fixture():
    operations = {
        "J0": [
            {"machines": {"M0": 1, "M4": 2}, "buffer_in": None, "buffer_out": "B"},
            {"machines": {"M2": 10, "M5": 11}, "buffer_in": "B", "buffer_out": None},
        ],
        "J1": [
            {"machines": {"M1": 2, "M4": 3}, "buffer_in": None, "buffer_out": "B"},
            {"machines": {"M2": 1, "M5": 2}, "buffer_in": "B", "buffer_out": None},
        ],
        "J2": [
            {"machines": {"M3": 3, "M4": 4}, "buffer_in": None, "buffer_out": "B"},
            {"machines": {"M2": 1, "M5": 2}, "buffer_in": "B", "buffer_out": None},
        ],
    }
    buffers = {"B": {"capacity": 1, "low_wip": 1}}
    os_seq = [("J0", 0), ("J1", 0), ("J2", 0),
              ("J0", 1), ("J1", 1), ("J2", 1)]
    ms = Encoder(operations).build_ms_map(["M0", "M2", "M1", "M2", "M3", "M2"])
    return operations, buffers, os_seq, ms


class DecoderProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.ops, self.buffers, self.os, self.ms = fixture()
        self.decoder = StageBufferWIPScheduler(self.ops, self.buffers)

    def test_default_compatible_and_event_edges(self):
        old = self.decoder.decode(self.os, self.ms)
        new = self.decoder.decode(self.os, self.ms, return_provenance=True)
        self.assertEqual(old, new[:3])
        prov = new[3]
        self.assertIsInstance(prov, DecodeProvenance)
        ids = sorted(list(prov.events) + [e.event_id for values in prov.buffer_events.values() for e in values])
        self.assertEqual(ids, list(range(1, len(ids)+1)))
        edges = {(e.src_event_id, e.dst_event_id, e.kind) for e in prov.active_dependencies}
        for key, events in prov.op_events.items():
            self.assertEqual(set(events), {"start", "complete", "release"})
            self.assertIn((events["start"], events["complete"], "processing"), edges)
            self.assertIn((events["complete"], events["release"], "completion_release"), edges)
            self.assertEqual(prov.events[events["release"]].time,
                             next(rec["release"] for rec in new[1] if (rec["job"], rec["op"]) == key))

    def test_blocking_unblocking_and_exact_job_source(self):
        _, schedule, _, prov = self.decoder.decode(self.os, self.ms, True)
        rec = next(x for x in schedule if (x["job"], x["op"]) == ("J2", 0))
        self.assertGreater(rec["release"], rec["end"])
        blocked_release = prov.op_events[("J2", 0)]["release"]
        unblock = [e for e in prov.active_dependencies if e.kind == "unblocking"
                   and e.dst_event_id == blocked_release]
        self.assertEqual(len(unblock), 1)
        self.assertEqual(unblock[0].buffer_id, "B")
        self.assertEqual(prov.events[unblock[0].src_event_id].kind, "start")
        self.assertEqual(prov.events[unblock[0].src_event_id].time,
                         prov.events[blocked_release].time)
        self.assertLess(unblock[0].src_event_id, blocked_release)
        for event in prov.buffer_events["B"]:
            self.assertEqual(event.level_after - event.level_before,
                             1 if event.action == "put" else -1 if event.action == "take" else 0)
            if event.action == "put":
                self.assertEqual(event.cause_event_id,
                                 prov.op_events[(event.job, 0)]["release"])
            if event.action == "take":
                self.assertEqual(event.cause_event_id,
                                 prov.op_events[(event.job, 1)]["start"])
        wip = [e for e in prov.active_dependencies if e.kind == "wip"]
        self.assertTrue(wip)
        for edge in wip:
            self.assertEqual(prov.events[edge.src_event_id].job,
                             prov.events[edge.dst_event_id].job)
            self.assertEqual(prov.events[edge.src_event_id].time,
                             prov.events[edge.dst_event_id].time)

    def test_machine_edges_only_if_release_is_simultaneous(self):
        ops = {
            "A": [{"machines": {"M": 1}, "buffer_in": None, "buffer_out": None}],
            "B": [{"machines": {"M": 3}, "buffer_in": None, "buffer_out": None}],
        }
        dec = StageBufferWIPScheduler(ops, {})
        _, _, _, prov = dec.decode([("A", 0), ("B", 0)],
                                   {("A", 0): "M", ("B", 0): "M"}, True)
        edges = [e for e in prov.active_dependencies if e.kind == "machine"]
        self.assertEqual(len(edges), 1)
        self.assertEqual(prov.events[edges[0].src_event_id].time,
                         prov.events[edges[0].dst_event_id].time)
        # A's machine is idle after A finishes while B waits for its own WIP.
        ops = {
            "A": [{"machines": {"M": 1}, "buffer_in": None, "buffer_out": None}],
            "B": [{"machines": {"X": 3}, "buffer_in": None, "buffer_out": "Q"},
                  {"machines": {"M": 1}, "buffer_in": "Q", "buffer_out": None}],
        }
        dec = StageBufferWIPScheduler(ops, {"Q": {"capacity": 1}})
        _, _, _, prov = dec.decode([("A", 0), ("B", 0), ("B", 1)],
                                   {("A", 0): "M", ("B", 0): "X", ("B", 1): "M"}, True)
        self.assertFalse([e for e in prov.active_dependencies if e.kind == "machine"])

    def test_low_wip_ceil_default(self):
        d = StageBufferWIPScheduler(self.ops, {"B": {"capacity": 4}})
        m, s, t = d.decode(self.os, self.ms)
        self.assertEqual(d.analyze(s, t, m)["shortage"]["per_buffer_low_wip"]["B"], 2)
