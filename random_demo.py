"""Watch one reproducible hand."""
from agents import RandomAgent
from environment import BlackjackEnvironment


def main():
    env = BlackjackEnvironment(seed=42)
    agent = RandomAgent(seed=7)
    print(env.render())
    while not env.done:
        action = agent.choose_action(env.state)
        print("Hit" if action == env.HIT else "Stick")
        _, reward, _ = env.step(action)
        print(env.render())
    print(f"Reward {reward:+d}")


if __name__ == "__main__":
    main()
