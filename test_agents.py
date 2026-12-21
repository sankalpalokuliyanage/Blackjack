import unittest

import agents


class AgentTests(unittest.TestCase):
    def test_random_baseline(self):
        a, b = agents.RandomAgent(7), agents.RandomAgent(7)
        sequence = [a.choose_action((16, 6, False)) for _ in range(100)]
        self.assertEqual(set(sequence), {0, 1})
        self.assertEqual(sequence, [b.choose_action((21, 1, True)) for _ in sequence])

    def test_first_visit_and_mean(self):
        agent = agents.MonteCarloAgent()
        a, b = (12, 6, False), (19, 6, False)
        agent.learn_episode([(a, 1, 0), (a, 1, 0), (b, 0, 1)])
        self.assertEqual(agent.counts[a][1], 1)
        self.assertEqual(agent.q[a][1], 1)
        self.assertEqual(agent.q[b][0], 1)
        agent.learn_episode([(a, 1, -1)])
        self.assertEqual(agent.q[a][1], 0)
        self.assertEqual(len(agent.q), 200)
        self.assertEqual(agent.choose_action(a, explore=False), 0)
