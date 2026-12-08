# RL assist-as-needed control of a simulated rehabilitation glove (COE550)

Ghinwa Ghamraoui, Nour Zebian · Lebanese American University · COE550 Reinforcement Learning, Fall 2026

A simulated soft glove helps a virtual stroke patient flex and extend one finger joint (MCP). The patient reduces its
effort when over-assisted (slacking) and recovers capacity across sessions in proportion to its effort. The project
has three parts:

1. **Reward design (SAC, per control step).** SAC-A (myopic: −error² − λ·gain² + success bonus) vs SAC-B (SAC-A plus
   a bonus for modeled effort and capacity gain), against five baselines and an oracle.
2. **Robustness.** Two held-out impairments (stiffer spastic finger, stretch reflex), stiffness randomization, a
   robustness-aware λ selection rule, a larger success bonus, and constrained SAC with a learned λ.
   Details: `NEW_EXPERIMENTS.md`.
3. **RL therapist (PPO, per session).** A higher-level agent sets how much the AAN glove helps in each of 30 sessions,
   with explainability (SHAP, response curves, an 8-rule decision tree). Details: `THERAPIST.md`.

All results hold inside the simulated patient model; no human subjects or hardware were involved.

## Key results

30-session therapy runs, evaluation seeds 100-104 (never used in training), means over training seeds.
Help = mean assistance gain; effort and recovery = patient effort u and capacity c at session 30 (training types);
spastic and reflex = success on the two held-out impairments.

| Controller | Help | Effort | Recovery | Success | Spastic | Reflex |
|---|---|---|---|---|---|---|
| AAN (classic, error-based) | 0.43 | 0.53 | 0.62 | 100% | 100% | 100% |
| SAC-A, λ = 0 (help is free) | 0.80 | 0.13 | 0.40 | 100% | 100% | 100% |
| SAC-A, λ = 0.2 (frugal) | 0.19 | 0.78 | 0.71 | 100% | 3% | 0% |
| SAC-A, λ = 0.05 + stiffness randomization (robust selection) | 0.31 | 0.60 | 0.65 | 100% | 83% | 99% |
| Constrained SAC (learned λ, 3 seeds) | 0.42 | 0.46 | 0.59 | 100% | 91% | 100% |
| RL therapist (PPO, 5 seeds; batched simulator) | 0.23 | 0.91 | 0.71 | 100% | 100% | 93% |

- **Part 1:** a small assistance penalty prevents slacking; the SAC-B recovery bonus did not raise effort, and a
  large one (β = 50) lowered it.
- **Part 2:** the most frugal policy fails on unseen impairments, because failing a stiff finger costs less than
  helping it (0.2 × (0.5² − 0.2²) × 80 ≈ 3.4 > success bonus 2). Selecting λ by success on stiffer *training*
  patients, or learning λ under a success constraint, restores robustness at the cost of more help.
- **Part 3:** on the same reward, the therapist scores 3.79 ± 0.05 vs 3.30 for the best constant AAN multiplier and
  3.14 for AAN. Recovery and effort are partly rewarded by construction; see `THERAPIST.md`.

Failures, bugs and reward exploitation are logged in `failures.md`.

## Install (Python 3.12, CPU only)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q            # 53 tests: dynamics, patient model, environment checks, Part 2 options, batched simulator
```

## Try a trained policy (no training needed)

```bash
# frugal SAC-A (λ = 0.2) on a training patient, then on the held-out stiff finger
python scripts/evaluate.py --policy checkpoints/sacA_l0.2/seed0/final.zip --type fast    --seeds 100 --out results/try_fast.csv
python scripts/evaluate.py --policy checkpoints/sacA_l0.2/seed0/final.zip --type spastic --seeds 100 --out results/try_spastic.csv

# baselines use the same command: --policy aan | zero | random | fixed_0.5 | fixed_1.0 | oracle
python scripts/evaluate.py --policy aan --type spastic --seeds 100 --out results/try_aan.csv

# RL therapist, rerun in the original environment
python scripts/verify_therapist_original.py --policy checkpoints/therapist/seed0/final.zip --seeds 100-100 --out results/try_therapist.csv

# demo video: free help vs priced help, side by side
python scripts/animate.py --policies checkpoints/sacA_l0/seed0/final.zip checkpoints/sacA_l0.2/seed0/final.zip \
    --labels "lambda = 0" "lambda = 0.2" --type fast --session 30 --out results/demo_slacking.mp4
```

Each CSV has one row per session (success rate, mean gain, effort, capacity, error, return).

## Layout

| Path | Content |
|---|---|
| `configs/default.yaml` | every constant (physics, patient types incl. held-out spastic and reflex, reward, SAC settings) |
| `envs/trajectory.py`, `envs/finger.py` | minimum-jerk reference; 1-DOF finger dynamics with feedforward + PD glove |
| `envs/patient.py` | virtual patient: effort (slacking), capacity (recovery), optional stretch reflex |
| `envs/finger_env.py` | Gymnasium environment; option for stiffness randomization |
| `envs/batch_sim.py`, `envs/therapist_env.py` | batched simulator (validated against `finger_env`) and the session-level therapist MDP |
| `agents/baselines.py`, `agents/session_policies.py` | per-step baselines (random, zero, fixed, AAN, oracle); session-level baselines |
| `agents/train_sac.py` | SAC (Parts 1-2; options `--k-range`, `--r-succ`) |
| `agents/train_lagrangian.py` | constrained SAC with a learned λ and an optional training curriculum |
| `agents/train_therapist.py` | PPO therapist |
| `scripts/evaluate.py` | therapy-run evaluation (30 sessions), one CSV row per session |
| `scripts/sweep.sh`, `scripts/eval_sweep.sh` | parallel training and evaluation sweeps |
| `scripts/make_figures.py`, `scripts/animate.py` | figures and demo videos |
| `scripts/*_lagrangian*`, `scripts/*therapist*`, `scripts/tune_session_baselines.py`, `scripts/validate_batch_sim.py` | Part 2 constrained SAC and Part 3 therapist pipelines |
| `checkpoints/` | the 71 trained policies (see below) |
| `failures.md` | failed checks, bugs and reward exploitation, with diagnoses |

Scripts write logs, CSVs and summary tables to `results/` (created on first run; not in the repository).

## Reproduce

```bash
# Part 1: SAC-A / SAC-B sweeps (one run takes 7-13 min on an Apple M2 Pro CPU; 4 in parallel)
bash scripts/sweep.sh lambda          # SAC-A, lambda in {0, 0.02, 0.05, 0.1, 0.2} x seeds 0-4
bash scripts/sweep.sh beta 0.2        # SAC-B at lambda* = 0.2, beta in {5, 20, 50}
bash scripts/eval_sweep.sh sacA       # every checkpoint x 6 patient types
bash scripts/eval_sweep.sh sacB

# Part 2: robustness
bash scripts/sweep.sh p2              # stiffness randomization at lambda = 0.2 and 0.05
bash scripts/sweep.sh p2fix           # success bonus 10 at lambda = 0.2, with and without randomization
python scripts/evaluate.py --policy checkpoints/sacA_l0.05/seed0/final.zip --type fast --k 0.75 \
    --out results/val_l0.05.csv       # robust selection: success on a stiffer training patient
python agents/train_lagrangian.py --seed 0 [--curriculum]   # constrained SAC (~30 min), seeds 0-2
bash scripts/eval_lagrangian.sh && python scripts/summarize_lagrangian.py

# Part 3: RL therapist
python scripts/validate_batch_sim.py
python scripts/tune_session_baselines.py
python agents/train_therapist.py --seed 0                    # seeds 0-4, ~25 min each
python scripts/summarize_therapist.py
python scripts/explain_therapist.py

# figures
python scripts/make_figures.py --tradeoff --y mean_u --csv "results/eval/*.csv" --out results/tradeoff.png
python scripts/make_figures.py --learning results/sacA_l0 results/sacA_l0.05 results/sacA_l0.2 --out results/learning.png
```

## Checkpoints

`checkpoints/<experiment>/seed<k>/final.zip` holds the 71 trained policies reported (55 MB), each with its
`config.yaml`:

| Folder | Part | Policies |
|---|---|---|
| `sacA_l{0,0.02,0.05,0.1,0.2}` | 1 | SAC-A, 5 λ × 5 seeds |
| `sacB_l0.2_b{5,20,50}` | 1 | SAC-B, 3 β × 5 seeds |
| `p2_sacA_l{0.05,0.2}_k0.25-1` | 2 | stiffness randomization, 2 × 5 seeds |
| `p2_sacA_l0.2_rs10`, `p2_sacA_l0.2_k0.25-1_rs10` | 2 | success bonus 10, without / with randomization, 2 × 5 seeds |
| `lagr_t0.9`, `lagr_adv_t0.9` | 2 | constrained SAC, without / with curriculum, 2 × 3 seeds |
| `therapist` | 3 | PPO therapist, 5 seeds |

## Acknowledgments

Gymnasium, Stable-Baselines3, PyTorch, NumPy, pandas, Matplotlib, SHAP and scikit-learn. AI-assisted development: code
drafted with Claude Code (Anthropic), then reviewed, run and tested by the author.
