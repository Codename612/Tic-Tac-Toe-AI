# Tic-Tac-Toe Neural Network (from scratch)

A tic-tac-toe agent built with a neural network written in **pure Python**: no NumPy, no PyTorch, no machine learning libraries. The forward pass, loss, backpropagation, and gradient descent are all hand-written. The network learns by imitating a perfect minimax player, and you can play against it in the terminal.

Only the standard library is used (`math`, `random`, `json`, `os`).

## How it works

```
 minimax teacher ──► dataset (4,520 positions) ──► neural network ──► agent you can play
   (perfect play)      board → best move(s)          9 → 32 → 9          picks the best legal square
```

1. **Game engine** (`engine.py`): board logic and a cached minimax search that scores every position as win (+1), draw (0), or loss (-1) for the player to move.
2. **Dataset**: every reachable, non-finished position (4,520 of them). Each one is stored from the mover's perspective with a target distribution over the 9 squares.
3. **Network** (`network.py`): a 9 → 32 → 9 multilayer perceptron trained with softmax cross-entropy and stochastic gradient descent.
4. **Agent**: runs the network on the current board and plays the highest-scoring legal square.

### Board and encoding

The board is a list of 9 integers: `1` = X, `-1` = O, `0` = empty. Squares are numbered row by row:

```
0 1 2
3 4 5
6 7 8
```

The network always sees the board **from the mover's point of view**: `+1` is "my piece", `-1` is "opponent's piece". The stored input is `[c * player for c in board]`, so one network plays both sides.

### Targets

Many positions have several equally good moves (the empty board has all nine). The target is therefore a distribution: `1 / len(best)` on every optimal move and `0` elsewhere. It always sums to 1, which the softmax gradient depends on.

### The network

```
input x (9)  ──►  hidden h = sigmoid(W·x + b)  (32)  ──►  logits s = V·h + c  (9)  ──►  softmax  ──►  probabilities p (9)
```

| Parameter | Shape | Meaning |
|---|---|---|
| `w` | 32 × 9 | hidden weights: `w[j][i]` connects input `i` to hidden neuron `j` |
| `b` | 32 | hidden biases |
| `v` | 9 × 32 | output weights: `v[k][j]` connects hidden neuron `j` to output `k` |
| `c` | 9 | output biases |

That is 617 learned parameters. Hyperparameters are `n_in`, `n_hid`, `n_out`, and the learning rate `lr`.

**Loss** (cross-entropy against the target distribution):

```
L = − Σₖ  target[k] · log(p[k])
```

**Backpropagation.** With softmax and cross-entropy, the output delta simplifies to `p[k] − target[k]`. The hidden deltas sum over all nine outputs:

```
δ_out[k] = p[k] − target[k]
δ_hid[j] = ( Σₖ δ_out[k] · v[k][j] ) · h[j] · (1 − h[j])
```

Each weight's gradient is its neuron's delta times the value that fed into it, and every parameter is updated with `param −= lr · gradient`. All gradients are computed before any parameter changes.

## Project structure

| File | Contents |
|---|---|
| `engine.py` | `LINES`, `winner`, `legal_moves`, `play`, cached `minimax`, `optimal_moves` |
| `network.py` | `sigmoid`, `softmax`, `Network` (`forward`, `predict`, `loss`, `gradients`, `train_step`), `check_gradients`, `save_network`, `load_network` |
| `main.py` | builds the dataset, runs the gradient check, trains (or loads saved weights), reports accuracy, lets you play |
| `weights.json` | saved network, created on the first run |

## Getting started

Requires Python 3 and nothing else.

```bash
python main.py
```

- **First run:** trains the network (about a minute for 100 epochs at `lr=0.01`), saves `weights.json`, prints the accuracy, then offers a game.
- **Later runs:** loads `weights.json` and goes straight to the game.
- **To retrain:** delete `weights.json`. Do this whenever you change the dataset, architecture, or training settings, since a stale file will otherwise load silently.

### Playing

Choose X (moves first) or O. Empty squares show their numbers; type a number from 0 to 8 to play there. Invalid input is rejected and re-prompted.

## Correctness checks

The project is built so that each stage can be verified independently.

| Check | Expected |
|---|---|
| Value of the empty board | `0` (perfect play draws) |
| Reachable positions | 5,478 total: 626 X wins, 316 O wins, 16 draws, 4,520 still open |
| Dataset size | 4,520 examples, each target sums to 1 |
| Opening replies | after X takes the center, optimal O replies are the four corners; after an X corner, the only reply is the center |
| Perspective test | after X plays the center, O's stored input has `-1` in the center |
| Gradient check | analytic and numerical gradients agree to about 1e-10 or better, for all four parameter groups |
| Save/load | a loaded network gives identical predictions to the original |

`check_gradients` nudges each parameter by ±1e-5, measures the change in loss, and compares it to the backprop gradient. Run it on a small network (`Network(n_hid=3)`) and a few examples. On the full 32-neuron network it takes minutes over the whole dataset.

## Results

Typical results with 32 hidden units, `lr=0.01`, 100 epochs, per-example SGD (exact numbers vary with the random seed):

| Metric | Result |
|---|---|
| Optimal-move accuracy over all 4,520 positions | about 98% |
| Final average loss | about 0.78 |
| Games vs. a random player (1,000 games, alternating sides) | about 93% wins, 4% draws, 2% losses |
| Games vs. a perfect player (1,000 games) | 0 wins, about 82% draws, about 18% losses |

The loss never reaches 0. When several moves are equally good, the target is spread out, and cross-entropy against a spread-out distribution has an unavoidable floor. Accuracy is the better progress measure.

## What the experiments showed

- **Learning rate and epochs trade off.** A single sigmoid neuron on AND needed far more epochs at `lr=0.01` than at `lr=0.5`. For the full network, `lr=0.1` for 15 epochs reaches about 96 to 97% accuracy, while `lr=0.01` for 100 epochs reaches about 98%.
- **Too few hidden neurons can fail.** On XOR, a network with 2 hidden neurons got stuck in roughly half of random starts, 3 hidden neurons solved it in about 97% of starts, and 4 in all of them.
- **Accuracy is not strength.** Going from about 97% to about 98% accuracy did not clearly reduce losses against a perfect player. The remaining mistakes are concentrated in early positions (1 to 6 pieces on the board), which every game passes through.
- **Cross-entropy pairs with softmax and sigmoid outputs.** The output delta reduces to `prediction − target`; squared error would leave an extra factor that vanishes when a neuron is confidently wrong.

## Known limitations

- It still loses roughly one in six games to a perfect opponent, because of errors in early-game positions.
- The agent is deterministic: it always plays the highest-probability legal square.
- The network is trained on every reachable position, so this is closer to compressing minimax into 617 numbers than to generalizing to unseen data.
- Training is plain per-example SGD at a fixed learning rate, so the loss is noisy near the end.
- Pure Python is slow, which is why the gradient check is run on a small network.
