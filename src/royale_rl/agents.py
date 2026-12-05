"""Baseline and Reinforcement Learning agents for `RoyaleEnv`."""

from __future__ import annotations

import json
import random
from pathlib import Path

from royale_rl.cards import CARD_REGISTRY, CardType
from royale_rl.engine import ArenaEngine, Side
from royale_rl.env import RoyaleEnv


class RandomAgent:
    """Selects uniformly among valid actions (with a small preference to play cards)."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def __call__(self, engine: ArenaEngine, side: Side) -> int:
        valid = [0]
        for h in range(4):
            if engine.can_play(side, h):
                for lane in (0, 1):
                    for depth in (0, 1):
                        valid.append(RoyaleEnv.encode_action(h, lane, depth))
        return self._rng.choice(valid)


class HeuristicAgent:
    """Rule-based agent that defends threatened lanes and pushes the weaker enemy lane."""

    def __init__(self, elixir_threshold: float = 5.5) -> None:
        self.elixir_threshold = elixir_threshold

    def __call__(self, engine: ArenaEngine, side: Side) -> int:
        player = engine.players[side]
        enemy = side.opponent

        # Check enemy threat per lane
        threat = [0.0, 0.0]
        for u in engine.units:
            if u.side == enemy and u.alive:
                threat[u.lane] += u.hp

        # Defend if a lane has enemy troops and we have at least 3 elixir
        if max(threat) > 0.0:
            defend_lane = 0 if threat[0] >= threat[1] else 1
            for h in range(4):
                if engine.can_play(side, h):
                    card = CARD_REGISTRY[player.hand[h]]
                    if card.card_type != CardType.SPELL or threat[defend_lane] > 600.0:
                        return RoyaleEnv.encode_action(h, defend_lane, 0)

        # Otherwise wait until elixir_threshold, then push the weaker enemy princess tower
        if player.elixir < self.elixir_threshold:
            return 0

        opp_towers = engine.towers[enemy]
        push_lane = 0 if opp_towers[0].hp <= opp_towers[1].hp else 1
        # Prefer highest-elixir playable troop for a push
        best_h = None
        best_cost = -1
        for h in range(4):
            if engine.can_play(side, h):
                spec = CARD_REGISTRY[player.hand[h]]
                if spec.card_type == CardType.TROOP and spec.elixir > best_cost:
                    best_cost = spec.elixir
                    best_h = h
        if best_h is not None:
            return RoyaleEnv.encode_action(best_h, push_lane, 1)
        return 0


class LinearQLearningAgent:
    """Zero-dependency linear function approximation Q-learning agent (TD(0))."""

    def __init__(
        self,
        obs_dim: int = RoyaleEnv.OBS_DIM,
        num_actions: int = RoyaleEnv.NUM_ACTIONS,
        lr: float = 0.01,
        gamma: float = 0.98,
        epsilon: float = 0.25,
        seed: int | None = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self._rng = random.Random(seed)
        # Weight matrix: num_actions x (obs_dim + 1) including bias term
        self.weights: list[list[float]] = [
            [self._rng.uniform(-0.02, 0.02) for _ in range(obs_dim + 1)]
            for _ in range(num_actions)
        ]

    def _q_value(self, obs: list[float], action: int) -> float:
        w = self.weights[action]
        return w[-1] + sum(wi * xi for wi, xi in zip(w, obs))

    def select_action(self, obs: list[float], valid_actions: list[int], explore: bool = True) -> int:
        if explore and self._rng.random() < self.epsilon:
            return self._rng.choice(valid_actions)
        return max(valid_actions, key=lambda a: self._q_value(obs, a))

    def update(
        self,
        obs: list[float],
        action: int,
        reward: float,
        next_obs: list[float],
        next_valid: list[int],
        done: bool,
    ) -> float:
        q_curr = self._q_value(obs, action)
        q_next = 0.0 if done else max(self._q_value(next_obs, a) for a in next_valid)
        td_error = reward + self.gamma * q_next - q_curr
        # Clip TD error for stability
        td_error = max(-5.0, min(5.0, td_error))

        w = self.weights[action]
        step = self.lr * td_error
        for i, xi in enumerate(obs):
            w[i] += step * xi
        w[-1] += step
        return abs(td_error)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "obs_dim": self.obs_dim,
                    "num_actions": self.num_actions,
                    "weights": self.weights,
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> LinearQLearningAgent:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        agent = cls(obs_dim=data["obs_dim"], num_actions=data["num_actions"], epsilon=0.0)
        agent.weights = data["weights"]
        return agent
