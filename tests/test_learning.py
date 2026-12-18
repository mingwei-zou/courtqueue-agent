"""Guard the experiment split and constrained decoding without downloading any weights."""
import unittest
from collections import Counter

from court_agent.benchmark import cases
from court_agent.compare import time_batches
from court_agent.learned import ACTIONS, assemble
from court_agent.sft import examples, digest


class LearningTests(unittest.TestCase):
    def test_balanced_distinct_training_set(self):
        rows = examples()
        self.assertEqual(Counter(y for _, y in rows), {a: 200 for a in ACTIONS})
        inputs = {x.casefold().strip(" ?.!,") for x, _ in rows}
        self.assertEqual(len({x for x, _ in rows}), 1000)
        self.assertFalse(inputs & {c.text.casefold().strip(" ?.!,") for c in cases()})
        self.assertEqual(digest(rows), digest(examples(42)))
        self.assertNotEqual(digest(rows), digest(examples(43)))

    def test_policies_discard_parameters_and_booking_never_guesses(self):
        for action in ("clarify", "rules"):
            p = assemble(action, "book court 2 at 17:00 tomorrow")
            self.assertEqual(p.model_dump(exclude_none=True), {"action": action})
        self.assertIsNone(assemble("join", "reserve court 1 at 4pm").day)
        self.assertIsNone(assemble("join", "reserve court 1 at 4:30pm").hour)
        with self.assertRaises(ValueError):
            assemble("write", "book court 2 at 17:00 tomorrow")

    def test_batch_timing_includes_partial_final_batch(self):
        class Batch:
            def batch(self, texts):
                return [assemble("check", t) for t in texts]
        plans, timing = time_batches(Batch(), ["today", "tomorrow", "court 3"], 2)
        self.assertEqual(len(plans), 3)
        self.assertEqual(timing["batches"], 2)
        self.assertEqual(plans["court 3"].court, 3)
