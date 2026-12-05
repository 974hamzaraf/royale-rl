"""royale-rl: Lightweight Clash Royale arena simulator and RL environment."""

from royale_rl.agents import HeuristicAgent, LinearQLearningAgent, RandomAgent
from royale_rl.cards import CARD_REGISTRY, DEFAULT_DECK, CardSpec, CardType
from royale_rl.engine import ArenaEngine, MatchResult, Side
from royale_rl.env import RoyaleEnv

__all__ = [
    "ArenaEngine",
    "CARD_REGISTRY",
    "CardSpec",
    "CardType",
    "DEFAULT_DECK",
    "HeuristicAgent",
    "LinearQLearningAgent",
    "MatchResult",
    "RandomAgent",
    "RoyaleEnv",
    "Side",
]
__version__ = "0.1.0"
