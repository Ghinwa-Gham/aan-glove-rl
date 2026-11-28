"""Minimum-jerk reference trajectory (Flash and Hogan 1985) and its inverse-dynamics torque.

One repetition lasts T_rep = 2 * T_half seconds: flexion 0 -> theta_tgt, then extension back to 0.
Time is continuous over an episode, repetition r covers t in [r*T_rep, (r+1)*T_rep).
tau_ref always uses the NOMINAL stiffness k, also for the spastic patient.
"""
import numpy as np

from envs.config import load_config


class Trajectory:
    def __init__(self, cfg=None):
        cfg = cfg or load_config()
        self.I = cfg["physics"]["I"]
        self.b = cfg["physics"]["b"]
        self.k = cfg["physics"]["k"]
        self.theta_tgt = np.deg2rad(cfg["trajectory"]["theta_tgt_deg"])
        self.T_half = cfg["trajectory"]["T_half"]
        self.T_rep = 2.0 * self.T_half

    def ref(self, t):
        """Return (theta_ref, theta_ref_dot, theta_ref_ddot, tau_ref); vectorized over t."""
        t = np.asarray(t, dtype=float)
        tr = np.mod(t, self.T_rep)
        flex = tr < self.T_half
        tau = np.where(flex, tr, tr - self.T_half) / self.T_half   # normalized time in [0, 1)
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        s_d = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / self.T_half
        s_dd = (60 * tau - 180 * tau**2 + 120 * tau**3) / self.T_half**2
        sign = np.where(flex, 1.0, -1.0)
        offset = np.where(flex, 0.0, 1.0)
        theta = self.theta_tgt * (offset + sign * s)
        theta_d = self.theta_tgt * sign * s_d
        theta_dd = self.theta_tgt * sign * s_dd
        tau_ref = self.I * theta_dd + self.b * theta_d + self.k * theta
        return theta, theta_d, theta_dd, tau_ref


def _demo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traj = Trajectory()
    t = np.linspace(0, traj.T_rep, 400, endpoint=False)
    th, thd, thdd, tau = traj.ref(t)
    print(f"peak tau_ref      : {tau.max():.3f} N m")
    print(f"peak velocity     : {np.abs(thd).max():.3f} rad/s")
    print(f"peak acceleration : {np.abs(thdd).max():.3f} rad/s^2")
    fig, ax = plt.subplots(3, 1, figsize=(6, 7), sharex=True)
    ax[0].plot(t, np.rad2deg(th)); ax[0].set_ylabel("angle [deg]")
    ax[1].plot(t, thd); ax[1].set_ylabel("velocity [rad/s]")
    ax[2].plot(t, tau); ax[2].set_ylabel("tau_ref [N m]"); ax[2].set_xlabel("time [s]")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("report/figures/reference.png", dpi=200)
    print("saved report/figures/reference.png")


if __name__ == "__main__":
    _demo()
