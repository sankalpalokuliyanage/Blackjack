import unittest

import agents


class AgentTests(unittest.TestCase):
    def test_random_baseline(self):
        a, b = agents.RandomAgent(7), agents.RandomAgent(7)
        sequence = [a.choose_action((16, 6, False)) for _ in range(100)]
        self.assertEqual(set(sequence), {0, 1})
        self.assertEqual(sequence, [b.choose_action((21, 1, True)) for _ in sequence])
