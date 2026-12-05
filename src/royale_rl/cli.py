"""Command-line interface for simulating matches and training RL agents."""

from __future__ import annotations

import argparse
from pathlib import Path

from royale_rl.agents import HeuristicAgent, LinearQLearningAgent, RandomAgent
from royale_rl.cards import CONTROL_DECK, DEFAULT_DECK
from royale_rl.engine import Side
from royale_rl.env import RoyaleEnv


def run_benchmark(episodes: int, opponent_name: str, seed: int) -> None:
    opponent = HeuristicAgent() if opponent_name == "heuristic" else RandomAgent(seed=seed + 1)
    env = RoyaleEnv(opponent_policy=opponent, blue_deck=DEFAULT_DECK, red_deck=CONTROL_DECK, seed=seed)
    blue_agent = HeuristicAgent()

    wins = losses = draws = 0
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        done = False
        while not done:
            action = blue_agent(env.engine, Side.BLUE)
            _, _, done, _, info = env.step(action)
        res = info["result"]
        if res.winner == Side.BLUE:
            wins += 1
        elif res.winner == Side.RED:
            losses += 1
        else:
            draws += 1

    print(
        f"Benchmark ({episodes} matches, Heuristic vs {opponent_name}): "
        f"W={wins} L={losses} D={draws} (winrate={wins / episodes * 100:.1f}%)"
    )


def run_train(episodes: int, opponent_name: str, save_path: str | None, seed: int) -> None:
    opponent = HeuristicAgent() if opponent_name == "heuristic" else RandomAgent(seed=seed + 1)
    env = RoyaleEnv(opponent_policy=opponent, blue_deck=DEFAULT_DECK, red_deck=CONTROL_DECK, seed=seed)
    agent = LinearQLearningAgent(seed=seed)

    wins = 0
    for ep in range(1, episodes + 1):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0.0
        while not done:
            valid = env.valid_actions(Side.BLUE)
            action = agent.select_action(obs, valid, explore=True)
            next_obs, reward, done, _, info = env.step(action)
            next_valid = env.valid_actions(Side.BLUE)
            agent.update(obs, action, reward, next_obs, next_valid, done)
            obs = next_obs
            ep_reward += reward

        if info["result"].winner == Side.BLUE:
            wins += 1
        agent.epsilon = max(0.05, agent.epsilon * 0.99)

        if ep % max(1, episodes // 5) == 0 or ep == episodes:
            print(
                f"Episode {ep:4d}/{episodes} | "
                f"reward={ep_reward:+6.2f} | "
                f"epsilon={agent.epsilon:.2f} | "
                f"cum_winrate={wins / ep * 100:5.1f}%"
            )

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        agent.save(save_path)
        print(f"Saved trained weights to {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="royale-rl", description="Clash Royale RL Simulator CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("benchmark", help="Run heuristic benchmark matches")
    bench.add_argument("--episodes", type=int, default=20)
    bench.add_argument("--opponent", choices=["random", "heuristic"], default="random")
    bench.add_argument("--seed", type=int, default=42)

    train = sub.add_parser("train", help="Train a Linear Q-Learning agent")
    train.add_argument("--episodes", type=int, default=50)
    train.add_argument("--opponent", choices=["random", "heuristic"], default="random")
    train.add_argument("--save", type=str, default=None)
    train.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "benchmark":
        run_benchmark(args.episodes, args.opponent, args.seed)
    elif args.command == "train":
        run_train(args.episodes, args.opponent, args.save, args.seed)


if __name__ == "__main__":
    main()
