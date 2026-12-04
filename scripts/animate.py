"""Demo video: side-by-side finger animation of two policies at the same therapy session.

python scripts/animate.py --policies checkpoints/sacA_l0/seed0/final.zip checkpoints/sacA_l0.2/seed0/final.zip \
    --labels "SAC-A, no assistance penalty" "SAC-A, lambda = 0.2" --type fast --session 30 --out report/demo.mp4

Each panel replays one repetition (4 s) of the chosen session of a therapy run: a three-segment finger (MCP angle
split across the joints 1 : 0.8 : 0.5 for a natural curl), the reference finger in grey, and bars for the patient's
torque and the glove's torque. The physics is the same 1-DOF model; the extra joints are only for display.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.baselines import make_policy  # noqa: E402
from envs.finger_env import FingerEnv  # noqa: E402

SEGMENTS_MM = (45.0, 25.0, 20.0)
JOINT_SPLIT = (1.0, 0.8, 0.5)


def record_session(policy_spec, ptype, session, seed):
    """Run a therapy run up to `session` and return per-step logs of that session."""
    env = FingerEnv(mode="therapy")
    policy = make_policy(policy_spec, seed=seed)
    obs, info = env.reset(seed=seed, options={"patient_type": ptype, "c": 0.3, "u": 1.0})
    for s in range(1, session + 1):
        if s > 1:
            obs, info = env.reset()
        policy.reset_session()
        log, done = [], False
        while not done:
            a = policy.act(obs, info)
            obs, _, done, _, info = env.step(np.array([2 * a - 1], dtype=np.float32))
            t = env.step_idx * env.dt_ctrl
            log.append(dict(theta=env.finger.theta, theta_ref=float(env.traj.ref(t)[0]), a=a, u=info["u"],
                            tau_p=info["tau_patient"], tau_a=info["tau_assist"], c=info["c"]))
    return log, env.steps_per_rep


def finger_xy(theta):
    pts, ang = [(0.0, 0.0)], 0.0
    for length, k in zip(SEGMENTS_MM, JOINT_SPLIT):
        ang -= k * theta                       # flexion curls the finger downward
        x, y = pts[-1]
        pts.append((x + length * np.cos(ang), y + length * np.sin(ang)))
    return np.array(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", nargs=2, required=True)
    ap.add_argument("--labels", nargs=2, required=True)
    ap.add_argument("--type", default="fast")
    ap.add_argument("--session", type=int, default=30)
    ap.add_argument("--rep", type=int, default=2, help="which repetition (0-4) of the session to show")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", default="report/demo.mp4")
    args = ap.parse_args()

    runs = []
    for spec in args.policies:
        log, n = record_session(spec, args.type, args.session, args.seed)
        runs.append(log[args.rep * n:(args.rep + 1) * n])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    artists = []
    for ax, label, run in zip(axes, args.labels, runs):
        ax.set_xlim(-10, 135)
        ax.set_ylim(-95, 30)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(label, fontsize=11)
        ref_line, = ax.plot([], [], "-", color="#BBBBBB", lw=7, solid_capstyle="round")
        fin_line, = ax.plot([], [], "-o", color="#0072B2", lw=7, ms=9, solid_capstyle="round", mfc="white")
        bar_ax = ax.inset_axes([0.70, 0.60, 0.28, 0.30])
        bars = bar_ax.barh([0, 1], [0, 0], color=["#D55E00", "#009E73"])
        bar_ax.set_yticks([0, 1], ["glove", "patient"])
        bar_ax.set_xlim(0, 0.6)
        bar_ax.set_xlabel("torque [N·m]", fontsize=8)
        bar_ax.tick_params(labelsize=8)
        txt = ax.text(0.0, 0.0, "", transform=ax.transAxes, fontsize=8.5, va="bottom")
        artists.append((ref_line, fin_line, bars, txt, run))
    fig.suptitle(f"Therapy session {args.session}, patient type '{args.type}' "
                 f"(grey: reference movement)", fontsize=11)

    def update(k):
        out = []
        for ref_line, fin_line, bars, txt, run in artists:
            step = run[k]
            ref = finger_xy(step["theta_ref"])
            cur = finger_xy(step["theta"])
            ref_line.set_data(ref[:, 0], ref[:, 1])
            fin_line.set_data(cur[:, 0], cur[:, 1])
            bars[0].set_width(abs(step["tau_a"]))
            bars[1].set_width(abs(step["tau_p"]))
            txt.set_text(f"assist gain a = {step['a']:.2f}\npatient effort u = {step['u']:.2f}   "
                         f"capacity c = {step['c']:.2f}")
            out += [ref_line, fin_line, txt, *bars]
        return out

    anim = animation.FuncAnimation(fig, update, frames=len(runs[0]), interval=50, blit=False)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    anim.save(args.out, writer=animation.FFMpegWriter(fps=20, bitrate=1800))
    fig_still = args.out.rsplit(".", 1)[0] + "_frame.png"
    update(len(runs[0]) // 4)
    fig.savefig(fig_still, dpi=150)
    print(f"saved {args.out} and {fig_still}")


if __name__ == "__main__":
    main()
