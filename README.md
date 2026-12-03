# Reinforcement Learning for Optimal Qubit Routing

![Python](https://img.shields.io/badge/python-3.11-blue)
![Qiskit](https://img.shields.io/badge/qiskit-2.x-6929C4)
![PyTorch](https://img.shields.io/badge/pytorch-CPU-EE4C2C)
![Gymnasium](https://img.shields.io/badge/gymnasium-env-0081A5)

A reinforcement-learning agent that routes quantum circuits onto chips with limited qubit
connectivity, inserting **fewer SWAP gates than Qiskit's SABRE router**.

> **Headline:** across 390 held-out circuits on 12 chips, the Double DQN agent uses
> **11.2% fewer SWAPs than SABRE** (SWAP ratio 0.888, 95% CI [0.877, 0.901]; win/tie/loss 311/40/39).
> On 4 chip sizes it never saw in training it saves **11.5%**. Every routed circuit passes an
> independent validity check.

*Course project for 22AIE401 Reinforcement Learning, Amrita Vishwa Vidyapeetham.*

<p align="center">
  <img src="runs/visuals/grid3x3_seed7.gif" alt="Agent (left) and SABRE (right) routing the same circuit on a 3x3 grid chip" width="720">
  <br>
  <em>The trained agent (left) and SABRE (right) routing the same circuit on a 3×3 grid. Orange edges are SWAPs, green edges are gates running.</em>
</p>

---

## Contents

- [The problem](#the-problem)
- [Quick start](#quick-start)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Results](#results)
- [Project structure](#project-structure)
- [Correctness guarantees](#correctness-guarantees)
- [Limitations](#limitations)
- [References](#references)

---

## The problem

A quantum circuit is a list of gates. A two-qubit gate such as `CX(q0, q3)` can only run when both
qubits sit on **neighbouring** positions of the chip. When they don't, the compiler inserts
**SWAP** gates to move qubits around. Each SWAP costs 3 extra CNOTs, which adds noise and depth.

> **Goal:** make every two-qubit gate runnable on the chip, using as few SWAPs as possible.

Optimal routing is NP-hard. The standard tool, **SABRE** (Qiskit's default router), is a greedy
heuristic. This project trains an agent to **learn** a better routing strategy.

**Why RL fits:**

- **Sequential:** every SWAP changes the layout, which changes the cost of every later gate.
- **Delayed reward:** whether a move was good only shows once later gates run.
- **No labelled data:** the simulator generates unlimited practice circuits.

---

## Quick start

Requires **Python 3.11**. A CPU build of PyTorch is enough.

**Windows (PowerShell)**

```powershell
git clone https://github.com/ryu077/rl-qubit-routing.git
cd rl-qubit-routing
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest
```

**Linux / macOS**

```bash
git clone https://github.com/ryu077/rl-qubit-routing.git
cd rl-qubit-routing
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest
```

Trained checkpoints are already included in `runs/`, so you can go straight to
[evaluating](#3-benchmark-against-sabre) or [visualising](#4-watch-the-agent-route-a-circuit)
without training.

---

## Usage

Everything runs through `main.py`. Every command has `-h` for its options.

| Command | What it does | Time (CPU) |
|---|---|---|
| `train-tabular` | Stage 1: tabular Q-learning on one small chip | ~1.5 min |
| `train-dqn` | Stage 2: Double DQN on a mix of 8 chips | ~2.5 min |
| `evaluate` | Benchmark agents vs greedy and SABRE on seen + unseen chips | ~10 s |
| `performance` | Full evaluation: training curves, benchmark plots, scaling studies, report | a few min |
| `visualize` | Animate the agent next to SABRE on one circuit | seconds |

Chip syntax: `line:N`, `ring:N`, `grid:RxC`, `star:N`. Seeds are fixed, so re-running gives the
same numbers.

### 1. Train the tabular agent

```bash
python main.py train-tabular          # -> runs/tabular/best.pkl, training_curve.png
```

### 2. Train the Double DQN agent

```bash
python main.py train-dqn              # -> runs/dqn/best.pt, training_curve.png
```

### 3. Benchmark against SABRE

```bash
python main.py evaluate --dqn runs/dqn/best.pt --tabular runs/tabular/best.pkl
# -> runs/eval/summary.md, summary.csv, results.csv, comparison.png

python main.py performance            # full report -> runs/performance/report.md
python main.py performance --quick    # smoke test (~1 min)
```

### 4. Watch the agent route a circuit

```bash
python main.py visualize --topology grid:3x3 --gates 12 --seed 7
python main.py visualize --topology star:6 --circuit "1-2,3-4,1-5,2-4"    # your own circuit
python main.py visualize --model runs/tabular/best.pkl --topology line:4  # the tabular agent
# add --no-show to only save files; the GIF and summary plot go to runs/visuals/
```

Left panel = agent, right panel = SABRE, same circuit and chip. Each node is a physical position,
labelled and coloured by the logical qubit on it. An orange edge is a SWAP, a green edge is a gate
running. The console prints the agent's decisions step by step.

### Extras

- `routing_app.py`: interactive Tkinter GUI that replays SABRE's routing step by step with narration
  (needs `tkinter`).
- `routing_demo.py`: the original SABRE animation used for the mid-review.

---

## How it works

### Key terms

| Term | Meaning |
|---|---|
| Physical position (P0, P1, …) | A fixed spot on the chip |
| Logical qubit (q0, q1, …) | A qubit from the circuit; it moves between positions through SWAPs |
| Layout | Which logical qubit currently sits on which position |
| **Waiting gate** | A two-qubit gate that hasn't run and has no earlier gate blocking it (gates sharing a qubit run in circuit order). Only its distance on the chip stops it from running. |

Example: in `1. CX(q0,q1)`, `2. CX(q2,q3)`, `3. CX(q1,q2)`, gates 1 and 2 are waiting. Gate 3
starts waiting only after both have run.

### The MDP

| Part | Definition |
|---|---|
| **State** | The current layout, the next K waiting gates, and the chip distance between each gate's two qubits |
| **Action** | One waiting gate + who moves: **A→B**, **B→A**, or **meet in the middle**, giving 3K actions on any chip |
| **Transition** | The simulator inserts the shortest-path SWAPs, runs the gate (plus any gates that became runnable for free) and returns the new state. Deterministic. |
| **Reward** | −1 per SWAP, +0.1 per gate run, a potential-based bonus as pairs get closer, a constant bonus on finishing |
| **Terminal** | All gates have run. Every action runs at least one gate, so every episode ends. |

**Reward design** (`routing/env.py`):

- The "pairs get closer" bonus is *potential-based shaping*, F = γ·Φ(s') − Φ(s) with
  Φ(s) = −0.2 × Σ(distance − 1) over the waiting gates. Ng, Harada & Russell (1999) proved this
  never changes which policy is optimal; it only makes the signal denser.
- The finishing bonus is constant. A bonus that grows with fewer SWAPs would depend on the episode
  history, which is not in the state, and would break the Markov property. The −1 per SWAP already
  rewards using fewer of them.
- Ties between equally short paths (rings, grids) are broken deterministically: BFS visits
  neighbours in index order. **Meet** = A walks ⌈(d−1)/2⌉ steps and B walks the rest.

### One action is a macro-action, not a single SWAP

On the line `P0–P1–P2–P3`, `CX(q0, q3)` needs 2 SWAPs:

| Action | Result |
|---|---|
| A→B | q0 moves P0→P1→P2 (2 SWAPs), then the CX runs |
| B→A | q3 moves P3→P2→P1 (2 SWAPs), then the CX runs |
| Meet | q0→P1 and q3→P2 (1 SWAP each), then the CX runs |

All three cost 2 SWAPs now, but each leaves a **different layout**, so later gates cost different
amounts. That difference is what the agent learns. This is the **options / semi-MDP** idea
(Sutton, Precup & Singh, 1999): the SWAP path itself is fixed by BFS, so the real decisions are
**which gate to serve next** and **who moves**. It also keeps the action count independent of chip
size and guarantees episodes end.

| Job | Done by |
|---|---|
| Shortest paths, inserting SWAPs, running gates, validity checks | Simulator (fixed rules) |
| **Which waiting gate to serve, and who moves** | **RL agent (learned)** |

### Learning

`Q(s, a)` is the expected total future reward of taking action `a` in state `s` and acting well
afterwards. Exploration is **ε-greedy**: random actions with probability ε, which shrinks over
training.

**Stage 1: tabular Q-learning** (small chips, 4–5 qubits). A table of Q-values updated after every
step:

```
Q(s,a) ← Q(s,a) + α [ r + γ · max_a' Q(s',a') − Q(s,a) ]
```

**Stage 2: Double DQN** (larger chips, 6–10+ qubits). A neural network estimates `Q(s, a)` from
per-action features, with a **replay buffer**, a slowly updated **target network**, Huber loss, and
the Double-DQN target to reduce overestimation:

```
target = r + γ · Q_target(s', argmax_a' Q_online(s', a'))
```

At inference the agent picks `argmax_a Q(s, a)` at each step. The output is the original circuit
plus the inserted SWAPs, verified against the chip's connections.

---

## Results

Seed-fixed test set: 30 random circuits × 30 CX gates per chip, from a seed different from
training and validation. Mean SWAPs per circuit, lower is better.

| Chip | SABRE | Greedy | **DQN** | DQN / SABRE | Win/tie/loss vs SABRE |
|---|---|---|---|---|---|
| line5 | 21.37 | 28.03 | **19.33** | 0.905 | 24/2/4 |
| line7 | 35.10 | 46.17 | **31.40** | 0.895 | 21/3/6 |
| ring6 | 17.53 | 24.07 | **15.93** | 0.909 | 22/3/5 |
| ring8 | 28.43 | 35.97 | **25.67** | 0.903 | 23/3/4 |
| grid2x3 | 13.30 | 18.73 | **12.00** | 0.902 | 20/4/6 |
| grid3x3 | 18.90 | 28.03 | **17.30** | 0.915 | 24/2/4 |
| star6 | 11.53 | 13.90 | **10.07** | 0.873 | 22/7/1 |
| star8 | 12.67 | 14.37 | **10.67** | 0.842 | 28/2/0 |
| line10 *(unseen)* | 55.97 | 73.80 | **49.80** | 0.890 | 25/1/4 |
| ring10 *(unseen)* | 38.40 | 52.13 | **34.83** | 0.907 | 24/4/2 |
| grid3x4 *(unseen)* | 25.93 | 34.50 | **22.33** | 0.861 | 27/2/1 |
| star10 *(unseen)* | 13.53 | 15.10 | **11.47** | 0.847 | 26/3/1 |

- All routings are 100% valid.
- Every DQN-vs-SABRE difference is significant (Wilcoxon signed-rank, p < 0.005).
- Tabular Q-learning on line4: 13.87 SWAPs vs SABRE 14.20 (ratio 0.977, not significant,
  p = 0.35); the DQN scores 11.80 on the same circuits.

| Training (Double DQN) | Benchmark vs SABRE |
|---|---|
| ![DQN training curve](runs/performance/training_dqn.png) | ![SWAP ratio vs SABRE](runs/performance/ratio_vs_sabre.png) |

Full tables (including depth, fidelity estimates and scaling studies):
[`runs/eval/summary.md`](runs/eval/summary.md) and
[`runs/performance/report.md`](runs/performance/report.md).

---

## Project structure

```
.
├── main.py                    # CLI: train-tabular / train-dqn / evaluate / performance / visualize
├── routing/
│   ├── topology.py            # Chips (line, ring, grid, star), BFS distances, deterministic shortest paths
│   ├── circuit.py             # Circuits as ordered two-qubit gates; random circuits; Qiskit import
│   ├── simulator.py           # Fixed rules: waiting gates, macro-actions, free gates, independent verifier
│   ├── features.py            # State encodings: exact key (tabular) and per-action features (DQN)
│   ├── env.py                 # Gymnasium environment: the MDP (state, masked 3K actions, reward, terminal)
│   ├── policies.py            # Shared routing loop + baselines: greedy, random, Qiskit SABRE
│   ├── q_learning.py          # Stage 1: tabular Q-learning
│   ├── dqn.py                 # Stage 2: Double DQN (replay buffer, target network, Huber loss)
│   ├── training.py            # Validation set, metrics logging, training curves
│   ├── evaluate.py            # Benchmark vs SABRE: tables, significance tests, plots
│   ├── performance.py         # Full performance report: scaling, fidelity, depth, runtime
│   └── visualize.py           # Side-by-side animation (agent vs SABRE) + summary plot
├── tests/                     # pytest suite: simulator, verifier, unitary equivalence, env API, agents
├── runs/                      # Trained checkpoints, logs, curves, benchmark results, animations
├── routing_app.py             # Interactive SABRE routing GUI (Tkinter)
├── routing_demo.py            # Original SABRE animation demo
└── requirements.txt
```

---

## Correctness guarantees

- **Connectivity:** every SWAP and gate is checked against the chip edges, inside the simulator and
  again by an independent verifier (`verify_routing`) on the final output.
- **Program order:** the agent can only choose *waiting* gates. The verifier re-checks that every
  gate is the next one on both of its qubits, so only gates on disjoint qubits are ever reordered.
- **Equivalence:** a test checks that the routed circuit's unitary equals the original's (up to the
  final qubit permutation) using Qiskit's `Operator`.
- **Termination:** every action runs at least one gate, so every episode ends.
- **Fair comparison:** SABRE gets the same circuits, chip and trivial initial layout
  (`layout_method="trivial"`, `optimization_level=0`), and its output passes the same verifier.
  Depth counts each SWAP as 3 CX for both methods.

---

## Limitations

- The comparison is **routing only**, from the same trivial initial layout. Qiskit's full pipeline
  also searches for a good initial layout (SabreLayout) and optimises at higher levels.
- CX depth is usually lower than SABRE's but not always (e.g. line10: 105.6 vs 102.3). The reward
  targets SWAP count, not depth.
- The DQN's per-action features include a one-step simulation of each action (the simulator is
  known and deterministic). What the network learns is how to weigh those consequences over the
  long run: untrained, the same network scores 31.9 SWAPs on validation, against 17.5 after
  training.

---

## References

- G. Li, Y. Ding, Y. Xie. *Tackling the Qubit Mapping Problem for NISQ-Era Quantum Devices* (SABRE), ASPLOS 2019.
- A. Y. Ng, D. Harada, S. Russell. *Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping*, ICML 1999.
- R. S. Sutton, D. Precup, S. Singh. *Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning*, Artificial Intelligence, 1999.
- H. van Hasselt, A. Guez, D. Silver. *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016.
- V. Mnih et al. *Human-level control through deep reinforcement learning*, Nature, 2015.
