# AI & Reinforcement Learning Guide (`royale-rl`)

This guide summarizes the core AI concepts behind `royale-rl` and how they connect to other strategy games (like **Chess** or **Dragon Ball Legends** team analysis).

## 1. The Three Main Paradigms of AI

| Paradigm | How it learns | Example in Games |
| --- | --- | --- |
| **Supervised Learning** | Learns from labeled input/output examples | Predicting win rates or best counter-decks from past match logs (Clash Royale, DB Legends) |
| **Reinforcement Learning (RL)** | Learns by trial and error through environment rewards | Training an agent to manage elixir and place cards in `RoyaleEnv` |
| **Search & Planning** | Explores future move trees systematically | Minimax / Alpha-Beta / MCTS for chess move evaluation and blunder detection |

## 2. How Reinforcement Learning Works in `royale-rl`

Every decision step follows the standard **Markov Decision Process (MDP)** loop:

1. **State (`obs`)**: A 22-dimensional vector capturing elixir, match timer, tower HP, lane troop strength, and playable cards.
2. **Action (`action`)**: One of 17 discrete choices (`0` = wait, `1..16` = play a card in a lane at defensive or offensive depth).
3. **Reward (`reward`)**: Positive for dealing tower damage, taking crowns, and winning; negative for taking damage or losing.
4. **Policy Update**: `LinearQLearningAgent` updates its action-value weights using TD(0):
   $$Q(s, a) \leftarrow Q(s, a) + \alpha \big[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\big]$$

## 3. Next Steps to Go Deeper

- **Upgrade from Linear Q-Learning to Deep RL**: Replace the linear weights with a small PyTorch MLP (DQN) or PPO via `stable-baselines3`.
- **Self-Play**: Train the Blue agent against past checkpoints of itself instead of only `RandomAgent` or `HeuristicAgent`.
- **Transfer to Chess & Other Games**: Combine tactical search (e.g., Stockfish/MCTS evaluations) with natural-language explanations to build an open-source chess improvement coach.
