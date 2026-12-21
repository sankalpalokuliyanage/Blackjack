"""Episodic training and matched, independent evaluation deals."""
from agents import MonteCarloAgent
from environment import BlackjackEnvironment


def play_hand(env, agent, *, learn=False):
    """Play the already dealt hand and return its terminal reward."""
    if env.done:
        raise RuntimeError("Reset before playing another hand.")
    episode = []
    state = env.state
    action = agent.choose_action(state, explore=learn)
    while True:
        new, reward, done = env.step(action)
        following = None if done else agent.choose_action(new, explore=learn)
        if learn:
            if isinstance(agent, MonteCarloAgent):
                episode.append((state, action, reward))
                if done:
                    agent.learn_episode(episode)
            else:
                agent.update(state, action, reward, new, done, following)
        if done:
            return reward
        state, action = new, following


def summarize(rewards):
    n = len(rewards)
    wins, losses = rewards.count(1), rewards.count(-1)
    return dict(hands=n, wins=wins, draws=n-wins-losses, losses=losses,
                win_pct=round(100*wins/n, 3), mean_reward=round(sum(rewards)/n, 6))


def train(agent, hands=100_000, seed=42, block=5000):
    if hands < 1 or block < 1:
        raise ValueError("Hands and block size must be positive.")
    env = BlackjackEnvironment(seed)
    history, rewards = [], []
    for i in range(1, hands + 1):
        env.reset()
        rewards.append(play_hand(env, agent, learn=True))
        if i % block == 0 or i == hands:
            history.append(dict(episode=i, **summarize(rewards)))
            rewards.clear()
    return history


def evaluate(agent, hands=20_000, seed=1_000_000):
    if hands < 1:
        raise ValueError("Provide at least one test hand.")
    env = BlackjackEnvironment(seed)
    rewards = []
    for i in range(hands):
        # Resync even when the last policy drew a different number of cards.
        env.reset(seed=seed+i)
        rewards.append(play_hand(env, agent))
    return summarize(rewards)
