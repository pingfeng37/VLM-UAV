import unittest

from reliable_vlm import (BS, CostModel, Domain, Facts, FondPlanner, Job,
                          NoCoverageError, Profile, State, Window, greedy_placement)
from reliable_vlm.deployment import plan_activation
from reliable_vlm.model import MIGRATE_CODE, NODE_FAIL, TRANSFER_FAIL, OFFLOAD_STATION


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.profile = Profile("m", 2, 100, 0, 0.2, 1, True)
        self.profiles = {"m": self.profile}
        pairs = frozenset({("a", "m"), ("b", "m")})
        self.facts = Facts(("a", "b"), pairs, pairs, bs_busy=True)
        self.state = State("m", code_loaded=frozenset({"a"}))

    def test_two_failures(self):
        domain = Domain(self.profiles, self.facts)
        policy = FondPlanner(self.profiles, CostModel(), 2).synthesize(self.facts, self.state)
        self.assertTrue(policy.report.covered)
        state = domain.apply(self.state, policy.lookup(self.state, 0), NODE_FAIL)
        move = policy.lookup(state, 1)
        self.assertEqual((move.kind, move.node), (MIGRATE_CODE, "b"))
        state = domain.apply(state, move, TRANSFER_FAIL)
        self.assertEqual(policy.lookup(state, 2).kind, OFFLOAD_STATION)

    def test_offline_station(self):
        domain = Domain(self.profiles, self.facts)
        for queued in (True, False):
            state = State("m", dead=frozenset({BS}), queued=queued)
            self.assertFalse(domain.applicable(state))
            with self.assertRaises(NoCoverageError):
                FondPlanner(self.profiles, CostModel(), 1).synthesize(self.facts, state)

    def test_capacity(self):
        facts = Facts(("b",), frozenset(), frozenset({("b", "m")}))
        actions = Domain(self.profiles, facts).applicable(State("m"))
        self.assertEqual([a.kind for a in actions], [OFFLOAD_STATION])

    def test_activation(self):
        args = dict(link_mbps=40, startup_s=0.5, code_loaded=False)
        move = plan_activation(self.profile, weights_loaded=True, **args)
        self.assertEqual(move.artifacts, ("code",))
        self.assertAlmostEqual(move.ready_s, 0.9)
        with self.assertRaises(ValueError):
            plan_activation(self.profile, weights_loaded=False, **args)
        full = plan_activation(self.profile, weights_loaded=False, preparation=True, **args)
        self.assertEqual(full.transfer_mb, 102)

    def test_overlap(self):
        jobs = [Job("a", "update", 5), Job("b", "update", 4)]
        schedule = greedy_placement(jobs, [Window(0, 6), Window(3, 9)])
        self.assertLessEqual(schedule.end("a"), schedule.start["b"])
        self.assertLessEqual(schedule.end("b"), 9)

