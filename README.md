# RL assist-as-needed control of a simulated rehabilitation glove (COE550)

Soft actor-critic (SAC) agents set the assistance gain of a simulated soft glove that helps a virtual stroke
patient flex and extend one finger joint (MCP). The patient reduces its effort when over-assisted (slacking) and
recovers capacity across sessions in proportion to its effort. Two rewards are compared:

- **SAC-A (myopic):** −tracking error² − λ·gain², plus a bonus per successful repetition.
- **SAC-B:** SAC-A plus a bonus for the modeled gain in patient effort and capacity.

Both are evaluated on 30-session therapy runs against five baselines (random, no assistance, fixed 0.5, fixed 1.0,
forgetting-factor AAN) and an oracle, on four training patient types and one held-out type (spastic).

## Install (Python 3.12, CPU only)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q            # 47 tests: dynamics, patient model, environment sanity checks, baselines
```

## Layout

| Path | Content |
|---|---|
| `configs/default.yaml` | every constant (physics, patient types, reward, SAC settings) |
| `envs/trajectory.py` | minimum-jerk reference movement |
| `envs/finger.py` | 1-DOF finger dynamics and the glove's feedforward + PD assistance |
| `envs/patient.py` | virtual patient: effort (slacking) and capacity (recovery) |
| `envs/finger_env.py` | Gymnasium environment (`mode="train"` or `"therapy"`, `reward="A"` or `"B"`) |
| `agents/baselines.py` | baseline policies with a common `act(obs, info)` interface |
| `agents/train_sac.py` | trains one SAC agent |
| `scripts/evaluate.py` | therapy-run evaluation, one CSV row per session |
| `scripts/sweep.sh`, `scripts/eval_sweep.sh` | parallel training and evaluation sweeps |
| `scripts/analytic_check.py` | compares the learned gain with the exact-torque gain 1 − u·c |
| `scripts/make_figures.py` | headline, trade-off and learning-curve figures from the CSVs |
| `tests/` | unit and sanity tests |

## Reproduce

```bash
# one agent (about 13 min on an Apple M2 Pro CPU)
python agents/train_sac.py --reward A --lam 0.05 --seed 0

# sweeps used in the report (4 runs in parallel)
bash scripts/sweep.sh lambda          # SAC-A, lambda in {0, 0.02, 0.05, 0.1, 0.2} x seeds 0-4
bash scripts/sweep.sh beta 0.2        # SAC-B at lambda* = 0.2, beta in {5, 20, 50} x seeds 0-4

# evaluation: therapy runs, 30 sessions, evaluation seeds 100-104
python scripts/evaluate.py --policy aan --type fast --sessions 30 --seeds 100-104 --out results/eval/aan_fast.csv
python scripts/evaluate.py --policy checkpoints/sacA_l0.2/seed0/final.zip --type spastic --out results/demo_spastic.csv
bash scripts/eval_sweep.sh sacA       # every checkpoint x 5 patient types
bash scripts/eval_sweep.sh sacB

# figures
python scripts/make_figures.py --headline --type fast --csv "results/eval/*_fast.csv" --out report/figures/headline_fast.png
python scripts/make_figures.py --tradeoff --y mean_u --csv "results/eval/*.csv" --out report/figures/tradeoff.png
python scripts/make_figures.py --learning results/sacA_l0 results/sacA_l0.2 --out report/figures/learning.png
```

## Checkpoints

`checkpoints/<experiment>/seed<k>/final.zip` holds the 40 trained policies reported (SAC-A for five λ values and
SAC-B for three β values at λ = 0.2, five seeds each), each with its `config.yaml` (settings, seed, git hash).
Checkpoints are included in the submission archive and are not pushed to GitHub.

## Acknowledgments

Gymnasium, Stable-Baselines3, PyTorch, NumPy, pandas and Matplotlib. AI-assisted development: code drafted with
Claude Code (Anthropic), then reviewed, run and tested by the author.
