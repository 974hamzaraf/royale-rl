"""Unit tests for the Clash Royale arena engine, RL environment, and agents."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from royale_rl.agents import HeuristicAgent, LinearQLearningAgent, RandomAgent
from royale_rl.cards import CARD_REGISTRY, CONTROL_DECK, DEFAULT_DECK
from royale_rl.engine import ArenaEngine, Side
from royale_rl.env import RoyaleEnv


class TestArenaEngine(unittest.TestCase):
    def test_initial_state_and_elixir_regen(self) -> None:
        engine = ArenaEngine(seed=1)
        self.assertEqual(len(engine.players[Side.BLUE].hand), 4)
        self.assertEqual(len(engine.players[Side.BLUE].queue), 4)
        start_elixir = engine.players[Side.BLUE].elixir
        engine.step(5)  # 1.0 second
        self.assertGreater(engine.players[Side.BLUE].elixir, start_elixir)
        self.assertLessEqual(engine.players[Side.BLUE].elixir, ArenaEngine.MAX_ELIXIR)

    def test_card_play_and_cycling(self) -> None:
        engine = ArenaEngine(seed=2)
        first_card = engine.players[Side.BLUE].hand[0]
        next_in_queue = engine.players[Side.BLUE].queue[0]
        cost = CARD_REGISTRY[first_card].elixir
        elixir_before = engine.players[Side.BLUE].elixir

        played = engine.play_card(Side.BLUE, hand_idx=0, lane=0, depth=1)
        self.assertTrue(played)
        self.assertAlmostEqual(engine.players[Side.BLUE].elixir, elixir_before - cost, places=4)
        self.assertEqual(engine.players[Side.BLUE].hand[0], next_in_queue)
        self.assertEqual(engine.players[Side.BLUE].queue[-1], first_card)

    def test_troops_damage_enemy_tower(self) -> None:
        engine = ArenaEngine(seed=3)
        # Put Giant in hand slot 0 and give full elixir
        engine.players[Side.BLUE].hand[0] = "giant"
        engine.players[Side.BLUE].elixir = 10.0
        initial_hp = engine.towers[Side.RED][0].hp

        self.assertTrue(engine.play_card(Side.BLUE, hand_idx=0, lane=0, depth=1))
        engine.step(80)  # 16 seconds
        self.assertLess(engine.towers[Side.RED][0].hp, initial_hp)

    def test_spell_reduces_enemy_tower_hp(self) -> None:
        engine = ArenaEngine(seed=4)
        engine.players[Side.BLUE].hand[0] = "fireball"
        engine.players[Side.BLUE].elixir = 10.0
        initial_hp = engine.towers[Side.RED][1].hp

        self.assertTrue(engine.play_card(Side.BLUE, hand_idx=0, lane=1, depth=1))
        self.assertLess(engine.towers[Side.RED][1].hp, initial_hp)

    def test_observation_vector_shape(self) -> None:
        engine = ArenaEngine(seed=5)
        obs = engine.observe(Side.BLUE)
        self.assertEqual(len(obs), RoyaleEnv.OBS_DIM)
        self.assertTrue(all(isinstance(v, float) for v in obs))


class TestRoyaleEnvAndAgents(unittest.TestCase):
    def test_full_episode_terminates(self) -> None:
        env = RoyaleEnv(
            opponent_policy=RandomAgent(seed=10),
            blue_deck=DEFAULT_DECK,
            red_deck=CONTROL_DECK,
            seed=10,
        )
        obs, _ = env.reset(seed=10)
        self.assertEqual(len(obs), RoyaleEnv.OBS_DIM)
        agent = HeuristicAgent()

        done = False
        steps = 0
        while not done and steps < 500:
            action = agent(env.engine, Side.BLUE)
            obs, reward, done, truncated, info = env.step(action)
            self.assertFalse(truncated)
            self.assertIsInstance(reward, float)
            steps += 1

        self.assertTrue(done)
        self.assertIsNotNone(info["result"])

    def test_q_learning_update_and_checkpoint(self) -> None:
        env = RoyaleEnv(opponent_policy=RandomAgent(seed=20), seed=20)
        agent = LinearQLearningAgent(seed=20)
        obs, _ = env.reset(seed=20)
        valid = env.valid_actions(Side.BLUE)
        action = agent.select_action(obs, valid)
        next_obs, reward, done, _, _ = env.step(action)
        td = agent.update(obs, action, reward, next_obs, env.valid_actions(Side.BLUE), done)
        self.assertGreaterEqual(td, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "q_weights.json"
            agent.save(ckpt)
            loaded = LinearQLearningAgent.load(ckpt)
            self.assertEqual(loaded.weights, agent.weights)


if __name__ == "__main__":
    unittest.main()
