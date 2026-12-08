"""Batched (vectorized) copy of the therapy simulation, for the session-level "therapist" agent.

It simulates N patients in parallel with numpy, one whole session (5 repetitions, 400 control steps, 2000 physics
substeps) per call, with the same equations as envs/finger.py, envs/patient.py and envs/finger_env.py:
  finger:   semi-implicit Euler, joint stops, implicit stretch-reflex damping (Finger.substep_reflex)
  glove:    tau_assist = clip(a * (tau_ref + Kp*e + Kd*edot), +-1)
  patient:  tau_p = clip(u * c_eff(t) * tau_ref + noise, +-1), noise drawn once per control step
            u <- clip(f_p*u + g_p*mean signed e_n, u_min, 1) after every repetition
            c <- clip(c + alpha*u_bar*(c_max - c) - delta*c, 0, c_max) after every session
  inner controller: the forgetting-factor AAN of agents/baselines.py, g <- clip(f*g + kappa*|e_n|, 0, 1),
            reset to g0 at each session start, using the error observed BEFORE each control step;
            the applied gain is a = clip(m * g, 0, 1), where m is the session's assistance multiplier
            (m = 1 is exactly the original AAN). With fixed_gain set, a = fixed_gain instead (for validation).
Only the random-number stream differs from the original environment, so results agree statistically, not bit for
bit; scripts/validate_batch_sim.py checks this.
"""
import numpy as np

from envs.config import load_config
from envs.trajectory import Trajectory

PARAM_KEYS = ["f_p", "g_p", "alpha", "delta", "c_max", "phi", "k_true", "sigma_tau", "reflex_k", "reflex_v"]


class BatchTherapy:
    def __init__(self, n, cfg=None, aan=(0.99, 0.1, 0.5)):
        self.cfg = cfg or load_config()
        c = self.cfg
        ph, gl = c["physics"], c["glove"]
        self.n = n
        self.I, self.b = ph["I"], ph["b"]
        self.dt, self.sub = ph["dt_phys"], ph["substeps"]
        self.th_min, self.th_max = np.deg2rad(ph["theta_min_deg"]), np.deg2rad(ph["theta_max_deg"])
        self.Kp, self.Kd, self.ta_max = gl["Kp"], gl["Kd"], gl["tau_assist_max"]
        self.tp_max, self.u_min = c["patient"]["tau_patient_max"], c["patient"]["u_min"]
        self.K = c["env"]["K"]
        self.e_tol = c["reward"]["e_tol"]
        traj = Trajectory(c)
        self.theta_tgt = traj.theta_tgt
        self.steps_per_rep = int(round(traj.T_rep / (self.dt * self.sub)))
        self.n_ctrl = self.K * self.steps_per_rep
        self.T_episode = self.K * traj.T_rep
        # reference at every substep start time, and at every control-step end time (for the error)
        ts = (np.arange(self.n_ctrl)[:, None] * self.sub + np.arange(self.sub)[None, :]) * self.dt
        self.ts = ts
        self.ref_th, self.ref_thd, _, self.ref_tau = (x for x in traj.ref(ts))
        self.err_ref = traj.ref((np.arange(self.n_ctrl) + 1) * self.dt * self.sub)[0]
        self.aan_f, self.aan_k, self.aan_g0 = aan

    def set_patients(self, params, c0, u0):
        """params: dict of arrays (length n) for PARAM_KEYS; c0, u0: arrays or scalars."""
        self.p = {k: np.broadcast_to(np.asarray(params[k], float), (self.n,)).copy() for k in PARAM_KEYS}
        self.c = np.broadcast_to(np.asarray(c0, float), (self.n,)).copy()
        self.u = np.broadcast_to(np.asarray(u0, float), (self.n,)).copy()

    def run_session(self, m, rng, fixed_gain=None):
        """Simulate one session for all patients. m: assistance multiplier per patient (array or scalar).

        Returns a dict of per-patient session statistics (all observable except u, c)."""
        n, p = self.n, self.p
        m = np.broadcast_to(np.asarray(m, float), (n,))
        th = np.zeros(n)
        thd = np.zeros(n)
        g = np.full(n, self.aan_g0)
        e_prev = np.zeros(n)
        kr, vr = p["reflex_k"], p["reflex_v"]
        has_reflex = bool(np.any(kr > 0))
        noise_all = rng.normal(size=(self.n_ctrl, n)) * p["sigma_tau"]
        abs_e = np.zeros((self.K, n))
        sgn_e = np.zeros((self.K, n))
        a_sum = np.zeros(n)
        a_sq = np.zeros(n)
        u_hist = np.zeros((self.K, n))
        n_succ = np.zeros(n)
        for j in range(self.n_ctrl):
            r = j // self.steps_per_rep
            if fixed_gain is None:
                g = np.clip(self.aan_f * g + self.aan_k * np.abs(e_prev), 0.0, 1.0)
                a = np.clip(m * g, 0.0, 1.0)
            else:
                a = np.broadcast_to(np.asarray(fixed_gain, float), (n,))
            noise = noise_all[j]
            for i in range(self.sub):
                tau_ref = self.ref_tau[j, i]
                t = self.ts[j, i]
                c_eff = self.c * (1.0 - p["phi"] * t / self.T_episode)
                tau_p = np.clip(self.u * c_eff * tau_ref + noise, -self.tp_max, self.tp_max)
                pd = self.Kp * (self.ref_th[j, i] - th) + self.Kd * (self.ref_thd[j, i] - thd)
                tau_a = np.clip(a * (tau_ref + pd), -self.ta_max, self.ta_max)
                tau = tau_p + tau_a
                thd_expl = thd + self.dt * (tau - self.b * thd - p["k_true"] * th) / self.I
                if has_reflex:
                    act = (kr > 0) & (thd < -vr)
                    drive = tau - kr * vr - p["k_true"] * th
                    thd_impl = (thd + self.dt * drive / self.I) / (1.0 + self.dt * (self.b + kr) / self.I)
                    thd = np.where(act, thd_impl, thd_expl)
                else:
                    thd = thd_expl
                th = th + self.dt * thd
                lo, hi = th < self.th_min, th > self.th_max
                th = np.where(lo, self.th_min, np.where(hi, self.th_max, th))
                thd = np.where(lo | hi, 0.0, thd)
            e = (self.err_ref[j] - th) / self.theta_tgt
            e_prev = e
            abs_e[r] += np.abs(e)
            sgn_e[r] += e
            a_sum += a
            a_sq += a * a
            if (j + 1) % self.steps_per_rep == 0:                 # end of repetition
                mabs = abs_e[r] / self.steps_per_rep
                n_succ += mabs <= self.e_tol
                u_hist[r] = self.u
                self.u = np.clip(p["f_p"] * self.u + p["g_p"] * sgn_e[r] / self.steps_per_rep, self.u_min, 1.0)
        u_bar = u_hist.mean(axis=0)
        c_old = self.c.copy()
        self.c = np.clip(self.c + p["alpha"] * u_bar * (p["c_max"] - self.c) - p["delta"] * self.c, 0.0, p["c_max"])
        steps = self.n_ctrl
        return dict(success_rate=n_succ / self.K, mean_a=a_sum / steps, mean_a2=a_sq / steps,
                    mean_abs_e_deg=np.rad2deg(self.theta_tgt) * abs_e.sum(0) / steps,
                    mean_signed_e=sgn_e.sum(0) / steps, rep_abs_e=abs_e / self.steps_per_rep,
                    mean_u=u_bar, c_start=c_old, c_end=self.c.copy(), u_end=self.u.copy())


def type_params(cfg, ptype, n, k_true=None):
    p = dict(cfg["patient_types"][ptype])
    out = {k: np.full(n, float(p.get(k, 0.0))) for k in PARAM_KEYS}
    if k_true is not None:
        out["k_true"] = np.broadcast_to(np.asarray(k_true, float), (n,)).copy()
    return out
