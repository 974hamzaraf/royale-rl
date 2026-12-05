"""Gymnasium-compatible Reinforcement Learning environment for Clash Royale."""

from __future__ import annotations

from typing import Any, Callable, Iterable

from royale_rl.cards import DEFAULT_DECK
from royale_rl.engine import ArenaEngine, Side

try:
    import gymnasium as gym
    import numpy as np

    _HAS_GYM = True
except ImportError:  # pragma: no cover - optional dependency
    gym = None
    np = None
    _HAS_GYM = False


class RoyaleEnv:
    """Discrete-action RL environment wrapping `ArenaEngine`.

    Action space (17 discrete actions):
        0: No-op (wait and accumulate elixir)
        1..16: Play card `hand_idx = (action - 1) // 4`
               in `lane = ((action - 1) % 4) // 2` (0=left, 1=right)
               at `depth = (action - 1) % 2` (0=defensive/back, 1=offensive/bridge)

    Observation space:
        22-dimensional float vector normalized roughly to [0, 2].
    """

    NUM_ACTIONS = 17
    OBS_DIM = 22

    def __init__(
        self,
        opponent_policy: Callable[[ArenaEngine, Side], int] | None = None,
        blue_deck: Iterable[str] = DEFAULT_DECK,
        red_deck: Iterable[str] = DEFAULT_DECK,
        decision_interval: int = 5,  # 5 ticks * 0.2s = 1.0s per agent decision
        dt: float = 0.2,
        seed: int | None = None,
    ) -> None:
        self.engine = ArenaEngine(blue_deck=blue_deck, red_deck=red_deck, dt=dt, seed=seed)
        self.opponent_policy = opponent_policy
        self.decision_interval = decision_interval

        if _HAS_GYM:
            self.action_space = gym.spaces.Discrete(self.NUM_ACTIONS)
            self.observation_space = gym.spaces.Box(
                low=0.0, high=2.0, shape=(self.OBS_DIM,), dtype=np.float32
            )

    @staticmethod
    def decode_action(action: int) -> tuple[int, int, int] | None:
        """Convert discrete action id into (hand_idx, lane, depth) or None for no-op."""
        if action <= 0 or action >= RoyaleEnv.NUM_ACTIONS:
            return None
        idx = action - 1
        hand_idx = idx // 4
        rem = idx % 4
        lane = rem // 2
        depth = rem % 2
        return hand_idx, lane, depth

    @staticmethod
    def encode_action(hand_idx: int, lane: int, depth: int) -> int:
        return 1 + hand_idx * 4 + lane * 2 + depth

    def valid_actions(self, side: Side = Side.BLUE) -> list[int]:
        actions = [0]
        for hand_idx in range(4):
            if self.engine.can_play(side, hand_idx):
                for lane in (0, 1):
                    for depth in (0, 1):
                        actions.append(self.encode_action(hand_idx, lane, depth))
        return actions

    def reset(self, seed: int | None = None) -> tuple[list[float], dict[str, Any]]:
        self.engine.reset(seed=seed)
        obs = self.engine.observe(Side.BLUE)
        return obs, {"time": self.engine.time}

    def step(self, action: int) -> tuple[list[float], float, bool, bool, dict[str, Any]]:
        prev_blue_hp = self.engine.total_tower_hp(Side.BLUE)
        prev_red_hp = self.engine.total_tower_hp(Side.RED)
        prev_blue_crowns = self.engine.players[Side.BLUE].crowns
        prev_red_crowns = self.engine.players[Side.RED].crowns

        decoded = self.decode_action(action)
        invalid_penalty = 0.0
        if decoded is not None:
            hand_idx, lane, depth = decoded
            played = self.engine.play_card(Side.BLUE, hand_idx, lane, depth)
            if not played:
                invalid_penalty = -0.02

        if self.opponent_policy is not None and not self.engine.done:
            opp_action = self.opponent_policy(self.engine, Side.RED)
            opp_decoded = self.decode_action(opp_action)
            if opp_decoded is not None:
                self.engine.play_card(Side.RED, *opp_decoded)

        self.engine.step(self.decision_interval)

        # Shaped reward: tower damage differential + crown bonus + terminal win/loss
        new_blue_hp = self.engine.total_tower_hp(Side.BLUE)
        new_red_hp = self.engine.total_tower_hp(Side.RED)
        dmg_dealt = (prev_red_hp - new_red_hp) / 1000.0
        dmg_taken = (prev_blue_hp - new_blue_hp) / 1000.0
        crown_delta = (
            (self.engine.players[Side.BLUE].crowns - prev_blue_crowns)
            - (self.engine.players[Side.RED].crowns - prev_red_crowns)
        )

        reward = dmg_dealt - dmg_taken + 1.5 * crown_delta + invalid_penalty

        terminated = self.engine.done
        if terminated:
            if self.engine.winner == Side.BLUE:
                reward += 5.0
            elif self.engine.winner == Side.RED:
                reward -= 5.0

        obs = self.engine.observe(Side.BLUE)
        info = {
            "time": self.engine.time,
            "result": self.engine.result() if terminated else None,
        }
        return obs, reward, terminated, False, info

    def render(self) -> str:
        return self.engine.render_ascii()
