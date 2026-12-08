# failures.md — odd agent behavior and failed checks (feeds the Discussion section)

### F1 — Gate G2 failed for SAC-A at λ = 0 (2026-12-04), diagnosed as a mis-specified gate, not a training failure

**Seen** (seeds 0 and 1, `fast` type, therapy runs of 30 sessions, evaluation seeds 100–104):

| check | expected (DESIGN G2/S9) | seed 0 | seed 1 |
|---|---|---|---|
| mean \|e\|, SAC λ=0 vs fixed 1.0 | SAC lower | 0.61° vs 0.33° | 0.60° vs 0.33° |
| analytic check, mean a at u·c = 0.2 / 0.5 / 0.8 (target 0.80 / 0.50 / 0.20, ±0.10) | all within ±0.10 | 0.77 / 0.69 / 0.59 | 0.75 / 0.66 / 0.54 |

Files: `results/eval/g2_sacA_l0_s0_fast.csv`, `results/eval/g2_sacA_l0_s1_fast.csv`, `results/eval/fixed_1.0_fast.csv`.

**Training itself worked.** Final training return at λ = 0 is 9.9 for all five seeds (maximum possible ≈ 10:
five success bonuses). Returns decrease monotonically with λ (9.9, 8.2, 6.9, 5.3, 2.8 on average) and are
consistent across seeds. The learned gain decreases as u·c increases, which is the right direction.

**Diagnosis 1 — at λ = 0 the reward is almost flat over gains, so 1 − u·c is not the optimum.**
Base return of a *constant* gain with effort frozen (fast type, 3 seeds):

| u·c | a=0.2 | a=0.4 | a=0.6 | a=0.8 | a=1.0 |
|---|---|---|---|---|---|
| 0.2 | −11.8 | 7.8 | 9.7 | 10.0 | 9.9 |
| 0.5 | 7.0 | 9.8 | 9.9 | 9.6 | 9.2 |
| 0.8 | 9.9 | 9.4 | 8.8 | 8.3 | 8.0 |

Any gain that keeps the error inside the 6° tolerance scores 8–10, because the error penalty in normalized units
is tiny (0.6° → e_n² ≈ 1e-4 per step). Nothing pushes a λ = 0 agent to land exactly on 1 − u·c.

**Diagnosis 2 — at λ > 0 the optimum is BELOW 1 − u·c.** Same table at λ = 0.1:

| u·c | a=0.2 | a=0.4 | a=0.6 | a=0.8 | a=1.0 |
|---|---|---|---|---|---|
| 0.2 | −13.4 | **1.4** | −4.7 | −15.6 | −30.1 |
| 0.5 | **5.4** | 3.4 | −4.5 | −16.0 | −30.8 |
| 0.8 | **8.3** | 3.0 | −5.6 | −17.3 | −32.1 |

The PD part of the glove corrects part of the deficit, so a gain well below 1 − u·c still keeps the mean error
under 6° and earns the bonus while paying less λ·a². SAC learned exactly this: at λ = 0.1 its gains are
0.27 / 0.21 / 0.16 (u·c = 0.2 / 0.5 / 0.8), close to the best constant gains above. Same pattern at
λ = 0.02, 0.05, 0.2 (S9 passes only at u·c = 0.8).

**Diagnosis 3 — "SAC beats fixed 1.0 on error" assumed engaged patients.** Fixed 1.0 overshoots only when the
patient is capable *and* trying. In a therapy run from c0 = 0.3, full assistance collapses effort to 0.1 within
4 sessions (see `results/sanity.md`), so u·c ≈ 0.03–0.05 and full assistance is almost exact (0.33°). Both
policies are far inside the tolerance; the comparison says nothing about learning.

**Conclusion.** The implementation and training are sound; the G2 / S9 criteria were written for an "exact
tracker" optimum that this reward does not have. This is itself a reportable finding about reward design:
the myopic reward with λ > 0 learns to **under-assist and sit inside the error tolerance**, using the glove's
PD feedback (the "keep error just under tolerance" exploitation predicted in HUMAN_PLAN §9 Q9). A first look
at λ = 0.05 (2 sessions, fast) shows the patient's effort staying near 1 (u = 0.97), i.e. no slacking.

**Action.** SAC-B NOT launched, as agreed: the owner decides. Proposed: (1) replace G2/S9 in DESIGN with
"SAC return ≥ best baseline return at the same λ" and "SAC gain decreases with u·c"; (2) report Diagnosis 2
in Discussion as reward exploitation; (3) launch SAC-B at λ* chosen by the pre-registered rule.

### F2 — reflex patient made the simulation unstable (2026-12-04), fixed
**Seen:** every policy, even full assistance, had ~50° mean error on the new reflex type.
**Cause:** the reflex torque k_r·(|θ̇| − v_r) acts like damping k_r; with an explicit velocity update,
dt·k_r/I = 0.01·0.4/0.0006 ≈ 6.7 > 2, which is numerically unstable.
**Fix:** `Finger.substep_reflex` applies the reflex damping implicitly (unconditionally stable); identical to the
old update when no reflex is active, so Part 1 results are unaffected (all tests pass). Reflex evaluations were rerun.
The reflex strength k_r = 1.0 was then chosen so that the AAN baseline still succeeds (100%) while low-assistance
policies are challenged; this choice was made after inspecting policy performance and is stated in the report.

### F3 — larger success bonus did not reliably fix brittleness (2026-12-05)
**Seen:** bonus 10 (training only) at λ = 0.2: no effect alone; with stiffness randomization reflex success 37%
on average but 0–79% across seeds. **Interpretation (tested 2026-12-08, `scripts/test_bonus_tie.py`,
`results/bonus_tie_test.md`):** a first guess was a near-tie between a robust and a frugal strategy. The test refuted
it: on the agents' own training reward (same 300 patients), the robust seed 1 scored 26.6 vs 20.6–21.9 for the others
(paired difference 4.8–6.0 ± ~0.7), and it helped more only on stiff fingers, not on easy ones. So the robust strategy
is better under bonus 10, and 4 of 5 seeds failed to find it: a learning/exploration failure. **Action:** the robust
selection rule (λ = 0.05) is reported as the fix; the bonus result is reported as partial.
