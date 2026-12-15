from copy import deepcopy
import unittest

from research.crossover_extended.run import INSTANCES
from .run import perturb, scenario_plan


class ScenarioTests(unittest.TestCase):
    def test_scenario_uses_operation_keys_and_copies_inputs(self):
        operations = {str(i): [{"machines": {"M1": 5, "M2": 6}, "buffer_out": "Q"},
                               {"machines": {"M3": 2}, "buffer_out": None}]
                      for i in range(11)}
        before = deepcopy(operations)
        scenarios = scenario_plan(INSTANCES[0], operations)
        self.assertEqual(scenarios, scenario_plan(INSTANCES[0], dict(reversed(list(operations.items())))))
        self.assertEqual(len({s["seed"] for s in scenarios}), 8)
        for scenario in scenarios:
            modified = perturb(operations, scenario)
            self.assertEqual(len(scenario["operations"]), 2)
            for job, ops in modified.items():
                expected = {"M1": 6, "M2": 8} if (job, 0) in scenario["operations"] else {"M1": 5, "M2": 6}
                self.assertEqual(ops[0]["machines"], expected)
                self.assertEqual(ops[1], before[job][1])
        self.assertEqual(before, operations)
