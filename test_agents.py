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

    def test_q_learning_target_and_bust(self):
        a = agents.QLearningAgent(alpha=0.5)
        s, new = (12, 4, False), (19, 4, False)
        a.q[new] = [0.8, -0.7]
        a.update(s, 1, 0, new, False, 1)
        self.assertAlmostEqual(a.q[s][1], 0.4)
        a.update(s, 1, -1, (22, 4, False), True)
        self.assertAlmostEqual(a.q[s][1], -0.3)

    def test_sarsa_selected_action(self):
        a = agents.SARSAAgent(alpha=1)
        s, new = (12, 4, False), (19, 4, False)
        a.q[new] = [0.8, -0.7]
        a.update(s, 1, 0, new, False, 1)
        self.assertEqual(a.q[s][1], -0.7)
        a.update(s, 0, 1, s, True)
        self.assertEqual(a.q[s][0], 1)
        with self.assertRaises(ValueError):
            a.update(s, 1, 0, new, False)
