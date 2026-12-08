"""1-DOF MCP finger: I*theta_ddot = tau_patient + tau_assist - b*theta_dot - k_true*theta.

Semi-implicit Euler: update velocity first, then angle with the NEW velocity (energy-stable for oscillators).
The glove inner loop (feedforward + PD) runs at 100 Hz; the agent's gain `a` is held over the 5 substeps.
"""
import numpy as np

from envs.config import load_config
from envs.trajectory import Trajectory


class Finger:
    def __init__(self, cfg=None, k_true=None):
        cfg = cfg or load_config()
        p = cfg["physics"]
        self.I, self.b = p["I"], p["b"]
        self.k_true = p["k"] if k_true is None else k_true
        self.dt = p["dt_phys"]
        self.substeps = p["substeps"]
        self.th_min = np.deg2rad(p["theta_min_deg"])
        self.th_max = np.deg2rad(p["theta_max_deg"])
        g = cfg["glove"]
        self.Kp, self.Kd, self.tau_a_max = g["Kp"], g["Kd"], g["tau_assist_max"]
        self.traj = Trajectory(cfg)
        self.theta = 0.0
        self.theta_dot = 0.0

    def reset(self):
        self.theta = 0.0
        self.theta_dot = 0.0

    def substep(self, tau_total):
        self.theta_dot += self.dt * (tau_total - self.b * self.theta_dot - self.k_true * self.theta) / self.I
        self.theta += self.dt * self.theta_dot
        self._limits()

    def substep_reflex(self, tau_total, k_r, v_r):
        """Substep with a flexor stretch reflex, active while extending faster than v_r.

        The reflex torque k_r * (-theta_dot - v_r) acts like extra damping k_r, which is far too stiff for an
        explicit velocity update at this time step (dt * k_r / I >> 2). The damping is therefore applied
        implicitly, which is unconditionally stable."""
        if k_r <= 0.0 or self.theta_dot >= -v_r:
            return self.substep(tau_total)
        drive = tau_total - k_r * v_r - self.k_true * self.theta
        self.theta_dot = (self.theta_dot + self.dt * drive / self.I) / (1.0 + self.dt * (self.b + k_r) / self.I)
        self.theta += self.dt * self.theta_dot
        self._limits()

    def _limits(self):
        if self.theta < self.th_min:
            self.theta, self.theta_dot = self.th_min, 0.0
        elif self.theta > self.th_max:
            self.theta, self.theta_dot = self.th_max, 0.0

    def assist_torque(self, a, t):
        """tau_assist = clip(a * (tau_ref + Kp*e + Kd*edot), +-tau_assist_max)."""
        th_ref, thd_ref, _, tau_ref = self.traj.ref(t)
        pd = self.Kp * (th_ref - self.theta) + self.Kd * (thd_ref - self.theta_dot)
        return float(np.clip(a * (tau_ref + pd), -self.tau_a_max, self.tau_a_max))

    def step_ctrl(self, a, patient, t):
        """Run one control step (5 substeps) starting at episode time t.

        `patient.torque(t, tau_ref)` gives the patient torque; its noise is held over the control step.
        Returns the mean (tau_patient, tau_assist) over the substeps, for logging.
        """
        tp_sum = ta_sum = 0.0
        for i in range(self.substeps):
            ti = t + i * self.dt
            tau_ref = float(self.traj.ref(ti)[3])
            tau_p = patient.torque(ti, tau_ref)
            tau_a = self.assist_torque(a, ti)
            p = getattr(patient, "p", {})
            self.substep_reflex(tau_p + tau_a, p.get("reflex_k", 0.0), p.get("reflex_v", 0.0))
            tp_sum += tau_p
            ta_sum += tau_a
        return tp_sum / self.substeps, ta_sum / self.substeps


class _DemoPatient:
    """Noise-free patient with fixed u*c, used only by the demo and tests."""

    def __init__(self, uc, T_episode=20.0):
        self.uc = uc

    def torque(self, t, tau_ref):
        return self.uc * tau_ref


def run_repetition(uc, a, cfg=None, k_true=None):
    """Simulate one repetition and return (t, theta, theta_ref)."""
    f = Finger(cfg, k_true=k_true)
    patient = _DemoPatient(uc)
    n = int(round(f.traj.T_rep / (f.dt * f.substeps)))
    ts, th, th_ref = [], [], []
    for j in range(n):
        t = j * f.dt * f.substeps
        f.step_ctrl(a, patient, t)
        tn = (j + 1) * f.dt * f.substeps
        ts.append(tn); th.append(f.theta); th_ref.append(float(f.traj.ref(tn)[0]))
    return np.array(ts), np.array(th), np.array(th_ref)


def _demo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = [(1, 0), (0.5, 0), (0.5, 0.5), (0.5, 1), (1, 1), (0, 1)]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    t0 = np.linspace(0, 4, 400, endpoint=False)
    ax.plot(t0, np.rad2deg(Finger().traj.ref(t0)[0]), "k--", lw=2, label="reference")
    print(f"{'(u*c, a)':>10} {'max |e| deg':>12} {'mean |e| deg':>13} {'signed extreme':>15}")
    for uc, a in cases:
        t, th, th_ref = run_repetition(uc, a)
        e = np.rad2deg(th_ref - th)
        print(f"{str((uc, a)):>10} {np.abs(e).max():12.2f} {np.abs(e).mean():13.2f} {e[np.abs(e).argmax()]:15.2f}")
        ax.plot(t, np.rad2deg(th), label=f"u*c={uc}, a={a}")
    ax.set_xlabel("time [s]"); ax.set_ylabel("angle [deg]"); ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("report/figures/openloop_check.png", dpi=200)
    print("saved report/figures/openloop_check.png")


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        _demo()
