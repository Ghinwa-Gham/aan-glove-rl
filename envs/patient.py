"""Virtual stroke patient with hidden effort u and capacity c (both hidden from the agent).

tau_patient = clip(u * c_eff(t) * tau_ref + noise, +-tau_patient_max)
c_eff(t)    = c * (1 - phi * t / T_episode)                       # within-session fatigue
Effort update, after every repetition (signed mean error e_bar):  u <- clip(f_p*u + g_p*e_bar, u_min, 1)
Recovery, between sessions:  c <- clip(c + alpha*u_bar*(c_max - c) - delta*c, 0, c_max)
The recovery rule is a DESIGN CHOICE (not fitted to clinical data). alpha is the recovery rate (eta in the report).
"""
import numpy as np

from envs.config import load_config


class Patient:
    def __init__(self, ptype, rng, c, u, cfg=None, sigma_override=None, T_episode=None):
        cfg = cfg or load_config()
        self.ptype = ptype
        self.p = dict(cfg["patient_types"][ptype])
        if sigma_override is not None:
            self.p["sigma_tau"] = sigma_override
        self.u_min = cfg["patient"]["u_min"]
        self.tau_max = cfg["patient"]["tau_patient_max"]
        self.T_episode = T_episode or (
            cfg["env"]["K"] * 2 * cfg["trajectory"]["T_half"]
        )
        self.rng = rng
        self.c = float(c)
        self.u = float(u)
        self.u_hist = []          # value of u DURING each repetition (before its update)
        self.noise = 0.0
        self.freeze_effort = False  # test hook for the analytic check (S9)

    @property
    def k_true(self):
        return self.p["k_true"]

    def new_noise(self):
        """Draw the torque noise once per control step; it is held over the substeps."""
        self.noise = float(self.rng.normal(0.0, self.p["sigma_tau"])) if self.p["sigma_tau"] > 0 else 0.0

    def c_eff(self, t):
        return self.c * (1.0 - self.p["phi"] * t / self.T_episode)

    def torque(self, t, tau_ref):
        tau = self.u * self.c_eff(t) * tau_ref + self.noise
        return float(np.clip(tau, -self.tau_max, self.tau_max))

    def reflex_torque(self, theta_dot):
        """Involuntary flexion torque when the finger is extended faster than reflex_v (0 for most types)."""
        k, v = self.p.get("reflex_k", 0.0), self.p.get("reflex_v", 0.0)
        return float(k * max(0.0, -theta_dot - v)) if k > 0 else 0.0

    def end_repetition(self, e_bar):
        self.u_hist.append(self.u)
        if not self.freeze_effort:
            self.u = float(np.clip(self.p["f_p"] * self.u + self.p["g_p"] * e_bar, self.u_min, 1.0))

    def _recovered(self):
        u_bar = float(np.mean(self.u_hist)) if self.u_hist else self.u
        c = self.c + self.p["alpha"] * u_bar * (self.p["c_max"] - self.c) - self.p["delta"] * self.c
        return float(np.clip(c, 0.0, self.p["c_max"]))

    def predict_recovery(self):
        """c after this session's recovery rule, WITHOUT changing the patient (used by SAC-B in training)."""
        return self._recovered()

    def end_session(self):
        c_old, c_new = self.c, self._recovered()
        self.c = c_new
        self.u_hist = []
        return c_old, c_new


def sample_training_patient(rng, cfg=None, sigma_override=None):
    cfg = cfg or load_config()
    e = cfg["env"]
    ptype = e["train_types"][int(rng.integers(len(e["train_types"])))]
    c_max = cfg["patient_types"][ptype]["c_max"]
    c = rng.uniform(e["train_c_low"], c_max)
    u = rng.uniform(e["train_u_low"], e["train_u_high"])
    return Patient(ptype, rng, c, u, cfg, sigma_override=sigma_override)


def _demo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = load_config()
    rng = np.random.default_rng(0)
    print("u after 5 repetitions with e_bar = 0, u0 = 1:")
    for t in cfg["patient_types"]:
        p = Patient(t, rng, 0.3, 1.0, cfg)
        for _ in range(5):
            p.end_repetition(0.0)
        print(f"  {t:8s} {p.u:.3f}")
    fig, axes = plt.subplots(1, 5, figsize=(15, 3), sharey=True)
    print("c after 30 sessions from c = 0.3:")
    for ax, t in zip(axes, cfg["patient_types"]):
        row = []
        for ub in (1.0, 0.3, 0.1):
            p = Patient(t, rng, 0.3, 1.0, cfg)
            cs = [p.c]
            for _ in range(30):
                p.u_hist = [ub] * cfg["env"]["K"]
                p.end_session()
                cs.append(p.c)
            ax.plot(cs, label=f"u_bar={ub}")
            row.append(f"{cs[-1]:.2f}")
        print(f"  {t:8s} u_bar 1.0/0.3/0.1 -> {' / '.join(row)}")
        ax.set_title(t); ax.set_xlabel("session"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("capacity c"); axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("report/figures/patient_check.png", dpi=200)
    print("saved report/figures/patient_check.png")


if __name__ == "__main__":
    import sys
    if "--demo" in sys.argv:
        _demo()
