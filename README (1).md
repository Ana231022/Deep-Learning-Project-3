# Reward Shaping in Sparse-Reward RL: When Do Hints Help, and When Do They Backfire?

**Author:** Ananya Bhatnagar (ab13093)
**Course:** Deep Learning, Fall 2026, NYU Tandon. Project 3, Topic 9 (Reinforcement learning)
**Report:** [`report.pdf`](report.pdf)

This project trains PPO agents on MiniGrid gridworlds with three reward designs and judges each one on the **true sparse task**:

| Reward design | What the agent gets each step |
|---|---|
| **Sparse** (baseline) | Only the task reward: `1 - 0.9 * t / T_max` on reaching the goal, else 0 |
| **Naive shaping** | A bonus for *being* close to the goal: `c * (1 - d(s') / D)` |
| **Potential-based shaping** (Ng et al., 1999) | A bonus for *getting* closer: `c * (gamma * Phi(s') - Phi(s))`, with `Phi = -distance` and `Phi = 0` at the goal |

## Key results

| Finding | Evidence |
|---|---|
| Naive shaping causes reward hacking: the agent learns to **avoid finishing** | Empty-8x8, c = 0.1: 2% success, episodes run to the 256-step limit; shaped return rises while true success falls |
| A back-of-the-envelope calculation predicted where naive shaping stops failing | Predicted threshold 0.006 to 0.015; measured: c = 0.003 → 100% success, c = 0.01 → 66%, c ≥ 0.03 → under 7% |
| Potential-based shaping reaches 90% success 25 to 40% sooner (median) | Consistent across grid sizes 5x5 to 16x16; not significant on the 5-seed main comparison (Welch's t-test, p = 0.12) |
| A large shaping scale hurts, even when shaping is potential-based | c = 1.0 needed 3x the samples of c = 0.1 and reached 94.7% success |
| A misleading potential slows learning and leaves a fragile policy | DoorKey-5x5: 47% more samples than sparse; greedy policy solves 38% of episodes vs. 93% for sparse |
| Sparse PPO did not fail on larger grids (hypothesis not supported) | 100% held-out success on every grid up to 16x16 |

<p align="center">
  <img src="figures/main_success.png" width="45%"/> <img src="figures/naive_shaped_vs_true.png" width="45%"/>
</p>

| Sparse | Naive (avoids the goal) | Potential-based |
|:---:|:---:|:---:|
| ![](figures/rollout_Empty-8x8_sparse.gif) | ![](figures/rollout_Empty-8x8_naive.gif) | ![](figures/rollout_Empty-8x8_potential.gif) |

## Repository structure

```
Deep-Learning-Project-3/
├── README.md
├── requirements.txt
├── report.pdf
├── reward_shaping_minigrid.ipynb   # all code: environments, PPO, experiments, analysis, figures
├── results/                        # one folder per training run (saved outputs, see below)
│   └── Empty-8x8__potential__s0.1__seed0/
│       ├── episodes.csv            # every training episode: step, true_return, shaped_return, length, success
│       ├── visits.npy              # cell visit counts, all of training
│       ├── late_visits.npy         # cell visit counts, last 20% of training
│       ├── agent.pt                # trained actor-critic weights
│       └── summary.json            # config + held-out evaluation + training time
└── figures/                        # every figure and table in the report, plus rollout GIFs
```

Run folders are named `<environment>__<reward mode>__s<scale>__seed<seed>`.

## Setup

**Google Colab (recommended).** Open `reward_shaping_minigrid.ipynb` in Colab and choose a **CPU runtime** (the networks are tiny, so a GPU does not help). The first code cell installs the dependencies and mounts Google Drive; results are saved to `MyDrive/rl_reward_shaping/`.

**Local.** Python 3.10 or newer:

```bash
git clone https://github.com/Ana231022/Deep-Learning-Project-3.git
cd Deep-Learning-Project-3
pip install -r requirements.txt
jupyter notebook reward_shaping_minigrid.ipynb
```

When not on Colab, the notebook saves to `./rl_reward_shaping/` instead of Google Drive.

## Running the experiments

Run the notebook top to bottom. Training cells skip any run whose results already exist, so after a disconnect, re-run the same cell and it continues where it stopped.

| Notebook section | What it does | Runs | Approx. time (Colab CPU) |
|---|---|---|---|
| 1–5 | Setup, shaping wrapper, PPO agent, training loop, held-out evaluation | – | – |
| 6 | Sanity check (deleted afterwards) | 1 | 1 min |
| 7a | **Main comparison:** sparse / naive / potential on Empty-8x8, 5 seeds | 15 | 25 min |
| 7b | **Controlled experiment 1:** shaping scale 0.03, 0.3, 1.0, 3 seeds | 18 | 30 min |
| 7c | **Controlled experiment 2:** grid size 5, 6, 8, 16, 3 seeds | 24 (6 reused from 7a) | 35 min |
| 7d | **Failure case:** DoorKey-5x5, 3 seeds | 9 | 20 min |
| 8–14 | Load results, learning curves, summary table, sweeps, heatmaps, screenshots, GIFs | – | 1 min |
| Extra cells (end) | Naive-scale crossover (c = 0.003, 0.01), greedy-policy check, shaped-vs-true figure, Welch's t-test | 6 | 10 min |

The total is about two hours on a Colab CPU runtime. To reproduce the figures without retraining, put the saved `results/` folder where the notebook expects it (see Setup) and run from section 8 onward.

## Configuration

**Environments:** `MiniGrid-Empty-{5,6,8,16}x{…}-v0`, `MiniGrid-DoorKey-5x5-v0`. Observation: 7x7x3 egocentric view (`ImgObsWrapper`), flattened. 7 discrete actions.

**Agent:** PPO with GAE. Separate actor and critic MLPs (2 x 64, tanh, orthogonal init).

| Hyperparameter | Value |
|---|---|
| Parallel envs x rollout length | 8 x 128 |
| Learning rate | 2.5e-4, linearly annealed |
| Epochs x minibatches | 4 x 4 |
| gamma, GAE lambda | 0.99, 0.95 |
| Clip, entropy coef., value coef. | 0.2, 0.01, 0.5 |
| Max grad norm | 0.5 |
| Training steps | Empty-8x8: 200k · 5x5: 100k · 6x6: 150k · 16x16: 500k · DoorKey: 300k |
| Shaping scale c | 0.1 by default; sweep over 0.003 to 1.0 |

**Evaluation protocol.** Training uses environment seeds `1000 * seed + k`. Each trained agent is then tested for 50 episodes on held-out environment seeds (10^6 and above) with the **sparse reward only**. Metrics: held-out success rate, held-out episode length, steps to 90% success (rolling 50-episode training success, median over seeds) and visitation heatmaps.

**Seeds.** 5 for the main comparison; 3 for the sweeps and DoorKey. Re-running the notebook reproduced every number in the summary table exactly.

**Compute.** Google Colab CPU runtime, one thread per run. A 200k-step run takes about 1.5 to 2 minutes on Colab; there is no GPU requirement.

## Acknowledgments

- The PPO implementation follows the single-file design of [CleanRL](https://github.com/vwxyzjn/cleanrl) `ppo.py` (Huang et al., 2022). It was rewritten for this project rather than copied.
- Environments: [MiniGrid](https://github.com/Farama-Foundation/Minigrid) (Chevalier-Boisvert et al., 2023).
- Parts of the code and report were drafted with the help of an AI assistant (Claude). All code was reviewed, run and verified by the author, and all reported numbers come from the author's own runs.

## References

- Ng, A. Y., Harada, D., and Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. ICML.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., and Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Huang, S., et al. (2022). CleanRL: High-quality single-file implementations of deep reinforcement learning algorithms. JMLR 23(274).
- Chevalier-Boisvert, M., et al. (2023). Minigrid & Miniworld: Modular & customizable reinforcement learning environments for goal-oriented tasks. NeurIPS Datasets and Benchmarks.

The full reference list is in the report.
