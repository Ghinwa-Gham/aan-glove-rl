# RL assist-as-needed control of a simulated rehabilitation glove (COE550)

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

## Install (Python 3.12, CPU only)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q            # 53 tests: dynamics, patient model, environment checks, Part 2 options, batched simulator
```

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
| `agents/train_lagrangian.py` | constrained SAC with a learned λ and an optional adversarial patient curriculum |
| `agents/train_therapist.py` | PPO therapist |
| `scripts/evaluate.py` | therapy-run evaluation (30 sessions), one CSV row per session |
| `scripts/sweep.sh`, `scripts/eval_sweep.sh` | parallel training and evaluation sweeps |
| `scripts/make_figures.py`, `scripts/animate.py` | figures and demo videos |
| `scripts/*_lagrangian*`, `scripts/*therapist*`, `scripts/tune_session_baselines.py`, `scripts/validate_batch_sim.py` | Part 2 constrained SAC and Part 3 therapist pipelines |
| `results/summary_*.md`, `failures.md` | generated result tables; failed checks and bugs with diagnoses |

## Reproduce

```bash
# Part 1: SAC-A / SAC-B sweeps (one run takes 7-13 min on an Apple M2 Pro CPU; 4 in parallel)
bash scripts/sweep.sh lambda          # SAC-A, lambda in {0, 0.02, 0.05, 0.1, 0.2} x seeds 0-4
bash scripts/sweep.sh beta 0.2        # SAC-B at lambda* = 0.2, beta in {5, 20, 50}
bash scripts/eval_sweep.sh sacA       # every checkpoint x 6 patient types
bash scripts/eval_sweep.sh sacB

# Part 2: stiffness randomization, larger success bonus, robust selection, constrained SAC
bash scripts/sweep.sh p2
bash scripts/sweep.sh p2fix
python scripts/evaluate.py --policy aan --type fast --k 0.75 --out results/demo_stiff.csv   # validation patient
python agents/train_lagrangian.py --seed 0 [--curriculum]   # constrained SAC (~30 min)
bash scripts/eval_lagrangian.sh && python scripts/summarize_lagrangian.py

# Part 3: RL therapist
python scripts/validate_batch_sim.py
python scripts/tune_session_baselines.py
python agents/train_therapist.py --seed 0                    # seeds 0-4, ~25 min each
python scripts/summarize_therapist.py
python scripts/verify_therapist_original.py --policy checkpoints/therapist/seed0/final.zip --out results/check.csv
python scripts/explain_therapist.py

# figures and demo
python scripts/make_figures.py --tradeoff --y mean_u --csv "results/eval/*.csv" --out report/figures/tradeoff.png
python scripts/animate.py --policies checkpoints/sacA_l0/seed0/final.zip checkpoints/sacA_l0.2/seed0/final.zip \
    --labels "lambda = 0" "lambda = 0.2" --type fast --session 30 --out report/demo_slacking.mp4
```

## Checkpoints

`checkpoints/<experiment>/seed<k>/final.zip` holds the 71 trained policies reported: Part 1 (SAC-A, SAC-B),
Part 2 (stiffness randomization, success bonus, constrained SAC) and Part 3 (therapist), with their configs
and logs. Checkpoints are not pushed to GitHub; checkpoints are in the submission archive.

## Acknowledgments

Gymnasium, Stable-Baselines3, PyTorch, NumPy, pandas, Matplotlib, SHAP and scikit-learn. AI-assisted development: code drafted with Claude Code (Anthropic), then
reviewed, run and tested by the author.
