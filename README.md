# royale-rl

A lightweight, deterministic **Clash Royale arena simulator** and **Reinforcement Learning (RL) benchmark environment** written in pure Python.

`royale-rl` lets researchers, students, and AI hobbyists train and evaluate agents on real-time strategy mechanics (elixir economy, 4-card hand cycling, 2-lane tower defense, troop targeting, and spell timing) completely offline—without touching live game servers or requiring heavy dependencies.

## Features

- **Zero-dependency core**: Runs out of the box on Python 3.10+ (with optional `gymnasium` + `numpy` spaces support).
- **Deterministic 2-lane simulator** (`ArenaEngine`):
  - Elixir regeneration (1x regulation + 2x double-elixir after 120s)
  - 8-card deck with 4-card active hand and FIFO cycle queue
  - Princess & King towers (King activates on damage or Princess Tower destruction)
  - Troops, buildings (with lifetime decay), splash damage, building-targeting units (Giant, Hog Rider), and spells (30% crown tower damage)
  - Regulation (180s) + Overtime (240s) + tiebreaker rules
- **Gymnasium-style RL Environment** (`RoyaleEnv`):
  - 22-dimensional normalized observation vector
  - 17 discrete actions (no-op + 4 hand slots × 2 lanes × 2 depths)
  - Action masking via `env.valid_actions()`
- **Baseline & RL Agents**:
  - `RandomAgent`
  - `HeuristicAgent` (lane-threat defense + weak-lane pushing)
  - `LinearQLearningAgent` (online TD(0) linear Q-learning with JSON checkpoint save/load)

## Quickstart

```bash
git clone https://github.com/974hamzaraf/royale-rl.git
cd royale-rl
pip install -e .
```

### Run a benchmark

```bash
royale-rl benchmark --episodes 20 --opponent random
```

### Train the RL agent

```bash
royale-rl train --episodes 100 --opponent random --save checkpoints/q_agent.json
```

### Python API

```python
from royale_rl import HeuristicAgent, RandomAgent, RoyaleEnv, Side

env = RoyaleEnv(opponent_policy=RandomAgent(seed=42), seed=42)
obs, _ = env.reset()
agent = HeuristicAgent()

done = False
while not done:
    action = agent(env.engine, Side.BLUE)
    obs, reward, done, _, info = env.step(action)

print(info["result"])
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Roadmap

- [ ] Expand card roster (air units, spawners, champion abilities)
- [ ] PyTorch / Stable-Baselines3 PPO self-play training example
- [ ] Official Clash Royale API deck importer & matchup evaluator
- [ ] Match replay exporter and 2D visualizer

## Disclaimer

This is an independent open-source simulation project built for AI/RL research and education. It is not affiliated with, endorsed, sponsored, or specifically approved by Supercell, and does not interact with or automate live Clash Royale game clients.

## License

MIT License — see [LICENSE](LICENSE).
