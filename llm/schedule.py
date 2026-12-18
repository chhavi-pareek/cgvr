"""PARITY for LLM-driven agents: ration the model, bound how far any agent drifts from it.

Every decision is served by the LLM or by a cheap surrogate. The LLM is slow (hundreds of ms a
call on one local model) and serial, so it can serve a small fraction of a crowd's decisions.
The question is which ones, and what the others are allowed to do meanwhile.

PARITY's answer is the one it gives for simulation fidelity, moved to decisions:
  * a per-agent ledger L_i accumulates the drift charged for every surrogate decision since the
    agent's last LLM decision (KL(surrogate || LLM) at that decision; by the chain rule their sum
    is the KL between the two trajectory laws over that stretch), and an LLM decision resets it;
  * a surrogate decision is admissible only if it keeps L_i under the cap -- otherwise the agent
    waits for the model (the cap outranks the call budget, as it outranks the frame budget);
  * replies take time, so requests are made AHEAD, for the decision each agent will make next,
    from its predicted context; an agent whose ledger could not absorb its next surrogate decision
    is requested first (mandatory), and the remaining budget goes to the agents the viewer can see
    whose surrogate would be most wrong (salience x expected drift -- the Lagrangian choice for a
    two-option menu at unit cost);
  * the drift charged per (persona, zone) class is learned from the replies themselves: every paid
    call shows what the surrogate would have said, so the scheduler never needs ground truth.

The benchmark measures the TRUE drift of every surrogate decision against the tabulated LLM
answer, so it can check whether the charged bound held.

Server: requests queue in order; the model serves one at a time, each taking a latency drawn from
the measured calls. A reply is the model's exact distribution for the prompt, which is
deterministic at temperature 0 -- so reading the table is exactly what a live call returns.
"""
from collections import deque

import numpy as np

from . import station
from .policy import FLOOR, Distilled, Marginal, Pairwise, kl
from .station import N_ACT

VIEW_PERIOD = 300          # the viewer moves to another zone every five minutes
REF_CAP = 10.0             # the fixed threshold time over which is also recorded, whatever the run's own cap
ADAPT_TAU, ADAPT_Q = 30.0, 0.25   # adaptive shares (round 16): smoothing (s) and the mandatory demand, as a share of the
                                  # budget, at which calibration and rehearsal get their full shares
FAR_SALIENCE = 0.25


class Server:
    """One GPU serving requests in order. Model 0 is the reference (7B); model 1, when given, a
    smaller one (1.5B) whose calls take its own measured latencies."""

    def __init__(self, P, latency, rng, small=None, rotations=None, rot_rng=None):
        self.P = [P] + ([small[0]] if small else [])
        # rotations: the model's answers with the options in each of the six rotated orders; each
        # call is asked in a uniformly random one, so a decision is a draw from their mean
        self.R, self.rot_rng = rotations, rot_rng
        self.lat = [np.asarray(latency)] + ([np.asarray(small[1])] if small else [])
        self.rng = rng
        self.q = deque()
        self.busy_until = 0.0
        self.busy_s = 0.0                   # model-seconds used
        self.done = []
        self.live = None                    # prune: is a request still worth serving when it starts?
        self.prio = None                    # prune: request class, smaller served first (FIFO within)
        self.rot_req = {}                   # rehearsal context -> the option order to ask it under
        self.dropped = 0
        self.calls = 0                      # reference-model calls
        self.small_calls = 0

    def submit(self, agent, ctx, step, model=0, front=False):
        (self.q.appendleft if front else self.q.append)((int(agent), int(ctx), float(step), int(model)))
        if model == 0:
            self.calls += 1
        else:
            self.small_calls += 1

    def cancel(self, agent):
        """Withdraw an agent's requests the model has not started; returns how many."""
        keep = deque(r for r in self.q if r[0] != agent)
        gone = [r for r in self.q if r[0] == agent]
        self.q = keep
        for *_, m in gone:
            if m == 0:
                self.calls -= 1
            else:
                self.small_calls -= 1
        return len(gone)

    def backlog(self, step):
        """Seconds until a request made now would be answered, on average."""
        return max(self.busy_until - step, 0.0) + sum(float(self.lat[m].mean()) for *_, m in self.q)

    def poll(self, step):
        """Replies complete by the end of this step, as (agent, ctx, p, model, rotation or -1)."""
        out = []
        while self.q and max(self.busy_until, self.q[0][2]) <= step + 1:
            if self.prio is not None and len(self.q) > 1:
                k = min(range(len(self.q)), key=lambda j: self.prio(self.q[j][0], self.q[j][3]))
                if k:
                    self.q.rotate(-k)
                    item = self.q.popleft()
                    self.q.rotate(k)
                    self.q.appendleft(item)
            agent, ctx, t_req, model = self.q.popleft()
            start = max(self.busy_until, t_req)
            if self.live is not None and not self.live(agent, ctx, model, start):
                self.dropped += 1                # nobody can use the reply: the model skips it
                continue
            dt = float(self.rng.choice(self.lat[model]))
            self.busy_until = start + dt
            self.busy_s += dt
            rot = int(self.rot_rng.integers(len(self.R))) if self.R is not None and model == 0 else -1
            if agent < 0 and ctx in self.rot_req:
                rot = self.rot_req.pop(ctx)       # a rehearsal serves no decision, so it may pick the order
            self.done.append((self.busy_until, agent, ctx, model, rot))
        keep = []
        for item in self.done:
            t, agent, ctx, model, rot = item
            if t <= step + 1:
                out.append((agent, ctx, self.P[model][ctx] if rot < 0 else self.R[rot][ctx], model, rot))
            else:
                keep.append(item)
        self.done = keep
        return out


# The reference policy carries a probability floor (llm/policy.FLOOR), so no action is ever below
# FLOOR / (1 + N_ACT * FLOOR), and ONE surrogate decision can never drift more than this from it.
PMIN = FLOOR / (1 + N_ACT * FLOOR)
E_MAX = float(np.log(1 / PMIN))


class DriftBound:
    """The drift the ledger charges for a surrogate decision at context c -- never an estimate.

    Seen contexts: EXACTLY KL(surrogate || LLM) there. A paid reply for c reveals the LLM's answer
    at c, so the surrogate's drift at c is known (and recomputed whenever the surrogate is refitted).
    Unseen contexts: E_MAX, the largest drift one decision can have at all. An estimate (the largest
    drift seen in the class, even with a 50% margin) under-charged unseen contexts by ~0.8 nats a
    decision; the worst case cannot, so true drift <= charged drift <= cap holds deterministically.
    Charging the worst case also makes an unfamiliar situation the first thing worth paying for."""

    # novel=True emulates contexts that never repeat (memory or dialogue in the prompt): a paid
    # reply says nothing EXACT about any later decision, so the exact branch is unavailable and
    # every decision is charged one of
    #   worst      E_MAX: the deterministic guarantee, at one surrogate decision per LLM decision;
    #   plugin     the predicted drift, no margin: no guarantee at all;
    #   conformal  the predicted drift plus a split-conformal margin: P(true <= charged) >= 1 - alpha
    #              for a decision exchangeable with the calibration decisions. The prediction is a
    #              kernel average of drift over paid replies at OTHER contexts (Hamming distance on
    #              the five factors); the margin is the ceil((m+1)(1-alpha))-th smallest residual on
    #              m calibration replies bought for uniformly random decisions and kept out of the
    #              predictor. Too few of them to form the quantile and the charge is E_MAX, so the
    #              bound degrades to the worst case rather than to a guess.
    #   crc        the same prediction plus a margin from conformal risk control (Angelopoulos et
    #              al. 2022) on the SIZE of the under-charge, not its probability -- a ledger adds
    #              decisions up, and per-decision coverage says nothing about how far the misses
    #              go. The margin is the smallest lam with (m/(m+1)) R(lam) + E_MAX/(m+1) <= 0 for
    #              the loss (true - charged)+ - eps * charged (non-increasing in lam, at most
    #              E_MAX), so for an exchangeable decision E[(true - charged)+] <= eps E[charged].
    #              Over a stretch (a stopping time of i.i.d. decisions, by Wald) the expected
    #              under-charge is at most eps times what was charged, at most eps * cap'; with the
    #              ledger run to cap' = cap / (1 + eta), Markov bounds the chance that a stretch's
    #              TRUE drift passes the cap by eps / eta = delta. delta = 1 is the expectation
    #              version: a stretch's expected true drift is within the cap. The margin needs
    #              about E_MAX / (eps E[charge]) calibration replies to exist at all, so a small
    #              delta is only affordable when the model serves a large share of decisions.
    #
    # risk (contexts that DO repeat): seen contexts keep their exact charge; an unseen context is
    # charged the kernel prediction plus the split-conformal quantile of recent residuals at level
    # alpha, the residuals taken when a calibration reply lands on a context still unseen at that
    # moment (so neither the surrogate nor the predictor has been fitted to it). The caller spends
    # a per-stretch risk budget over these charges (Run: alpha/2, alpha/4, ...), so by a union
    # bound a stretch's true drift passes the cap with probability at most the budget; stretches
    # with no estimated charge keep the deterministic cap. Too few residuals for a level and the
    # charge is E_MAX, the certified worst case.
    # aci = gamma: adaptive conformal inference (Gibbs and Candes 2021) on the risk charges. Every
    # calibration residual is first scored against the charge it would have got at the first
    # level (alpha/2) as it stands; a miss lowers that level by gamma (1 - alpha/2), a cover
    # raises it by gamma alpha/2, and every level is scaled with it. Whatever the residuals do
    # over time, the long-run miss rate of those scored charges tends to alpha/2; the residual
    # stream is not stationary (the surrogate is still learning and the crowd still spreading in
    # the first minutes), which is where the plain window under-charged.
    def __init__(self, novel=False, bound="worst", alpha=0.1, tau=0.5, delta=0.05, eta=0.25, scn=station,
                 rotations=False, window=200, aci=None, aci_mode="cal", wtau=None, wdecay=None, strata=False,
                 kernel="dense"):
        self.n_ctx = scn.N_CTX
        # order-free reference (rotations): a reply shows the answer under ONE order, the reference
        # is the mean over all six; the charge is a bound that is exact once all six are seen
        self.rotations, self.rot_seen = rotations, {}
        self.p = {}                    # context -> LLM distribution, from paid replies
        self.exact = {}
        self.p15, self.exact15 = {}, {}  # the small model's answers, and its exact drift from the LLM
        self.novel, self.bound, self.alpha, self.tau = novel, bound, alpha, tau
        self.delta, self.eta = delta, eta
        self.train, self.cal = [], []  # (ctx, p) of paid replies; cal = the random ones
        self.charge = np.full(self.n_ctx, E_MAX)
        self.q_hat = np.inf
        self.res = deque(maxlen=window)          # risk: residuals at contexts unseen when paid
        # weighted margin (off unless set): residual i weighs exp(-h(c, c_i) / wtau), its context's
        # distance from the charged one, times wdecay ** its age in residuals
        self.wtau, self.wdecay = wtau, wdecay
        # event strata (off unless set): a residual counts only for contexts in the same state of the scenario's
        # known event (the museum's alarm), Mondrian conformal by that factor; a scenario without one is unchanged
        ev = getattr(scn, "EVENT_PART", None) if strata else None
        self.ev = np.asarray(scn.ctx_parts(np.arange(self.n_ctx))[ev]) if ev is not None else None
        self.res_c, self.res_i, self.res_n = deque(maxlen=window), deque(maxlen=window), 0
        # post hoc (round 9): calibration aimed at high predicted drift; each residual carries its importance weight
        # (uniform over the pool / the probability it was drawn with), the test point the largest possible weight
        self.res_w, self.w_test = deque(maxlen=window), None
        self.parts = np.stack(scn.ctx_parts(np.arange(self.n_ctx)), 1) if wtau else None
        # aci_mode "cal": the level adapts to calibration residuals; "spent": to the charges actually
        # spent, each scored once its context has been answered (delayed feedback)
        self.aci, self.a_t, self.aci_err, self.aci_mode = aci, alpha / 2, [], aci_mode
        self.pred = np.full(self.n_ctx, E_MAX)
        self.G = getattr(scn, "G", None)
        # a context space too large for the dense matrix (and not granular) always gets the factored kernel
        if (kernel == "factored" or (self.n_ctx > 6000 and self.G is None)) and bound == "risk" and not novel:
            # post hoc (round 15): exp(-h/tau) is a product over the context factors of (1 - g) I + g 11^T, g = exp(-1/tau),
            # so the kernel sums over every context take one pass per factor: O(n_ctx F) time and O(n_ctx) memory,
            # never the dense n_ctx^2 matrix (equal to it to rounding; off by default)
            self.sizes, self.gam, self.K, self.G = tuple(scn.SIZES), np.exp(-1.0 / tau), None, None
            assert int(np.prod(self.sizes)) == self.n_ctx
        elif self.G and bound == "risk" and not novel:
            # round 13, granular scenario: the kernel factorizes over the base context and the ignored factor
            # (weight 1 for the same value, exp(-1/tau) otherwise), so it is never built densely
            bp = np.stack(scn.base.ctx_parts(np.arange(scn.base.N_CTX)), 1)
            self.Kb = np.exp(-(bp[:, None, :] != bp[None, :, :]).sum(2) / tau)
            self.gam, self.K = np.exp(-1.0 / tau), None
        elif novel or bound == "risk":
            parts = np.stack(scn.ctx_parts(np.arange(self.n_ctx)), 1)
            h = (parts[:, None, :] != parts[None, :, :]).sum(2).astype(np.float64)
            self.K = np.exp(-h / tau)
            np.fill_diagonal(self.K, 0.0)            # a context never predicts itself

    def observe(self, c, p, calib=False, rot=-1):
        self.p[int(c)] = p
        if rot >= 0:
            self.rot_seen.setdefault(int(c), {})[rot] = p
        (self.cal if calib else self.train).append((int(c), p))
        if int(c) in self.p15:
            self.exact15[int(c)] = float(kl(self.p15[int(c)], p)[0])

    def observe_small(self, c, q):
        self.p15[int(c)] = q
        if int(c) in self.p:
            self.exact15[int(c)] = float(kl(q, self.p[int(c)])[0])

    def small_charge(self, c):
        """A small-model decision at c: its drift from the LLM, exact once both have answered at c,
        else the worst case."""
        return np.array([self.exact15.get(int(x), E_MAX) for x in np.atleast_1d(c)])

    def certify(self, c, q):
        """Upper bound on KL(q || reference) at context c from the replies seen there. Plain: the
        reply IS the reference, so it is exact. Order-free: with k of the six orders seen, every
        action's mean probability is at least (sum of the seen answers) / 6 + (6 - k) / 6 * PMIN
        (no answer is below PMIN), and KL is decreasing in the reference, so KL(q || that lower
        envelope) bounds it -- E_MAX at k = 0 (up to q's entropy), exact at k = 6."""
        if not self.rotations:
            return float(kl(q, self.p[int(c)])[0])
        seen = self.rot_seen[int(c)]
        m = sum(seen.values()) / N_ACT + (N_ACT - len(seen)) / N_ACT * PMIN
        q = np.atleast_2d(q)[0]
        return float((q * (np.log(q) - np.log(m))).sum())

    def refresh(self, sur):
        if not self.p:
            return
        c = np.fromiter(self.p.keys(), np.int64)
        if self.rotations:
            q = sur(c)
            self.exact = {int(x): self.certify(x, q[j]) for j, x in enumerate(c)}
            if self.bound == "risk":
                self._predict()
            return
        k = kl(sur(c), np.vstack([self.p[int(x)] for x in c]))
        self.exact = dict(zip(c.tolist(), k.tolist()))
        if self.novel and self.bound != "worst":
            self._conformal(sur)
        elif self.bound == "risk":
            self._predict()

    def _predict(self):
        """Risk: each context's predicted charge, the kernel average of its neighbours' charges."""
        s = np.fromiter(self.exact.keys(), np.int64)
        if self.K is None:
            (self._predict_granular if self.G else self._predict_factored)(s, np.fromiter(self.exact.values(), float))
            return
        w = self.K[:, s].sum(1)
        self.pred = np.where(w > 0, self.K[:, s] @ np.fromiter(self.exact.values(), float) / np.maximum(w, 1e-300),
                             E_MAX)

    def _predict_granular(self, s, v):
        """_predict for a granular scenario: the same sums, over the base contexts and the factor's values."""
        nb, G, g = self.Kb.shape[0], self.G, self.gam
        A, C = np.zeros((nb, G)), np.zeros((nb, G))
        np.add.at(A, (s // G, s % G), v)
        np.add.at(C, (s // G, s % G), 1.0)
        num = ((1 - g) * (self.Kb @ A) + g * (self.Kb @ A.sum(1))[:, None]).ravel()
        den = ((1 - g) * (self.Kb @ C) + g * (self.Kb @ C.sum(1))[:, None]).ravel()
        num[s] -= v                                   # a context never predicts itself
        den[s] -= 1.0
        self.pred = np.where(den > 1e-10, num / np.maximum(den, 1e-300), E_MAX)

    def _predict_factored(self, s, v):
        """_predict without the dense kernel: one pass per context factor (the contexts are mixed-radix indices)."""
        g = self.gam
        num, den = np.zeros(self.n_ctx), np.zeros(self.n_ctx)
        num[s], den[s] = v, 1.0
        num, den = num.reshape(self.sizes), den.reshape(self.sizes)
        for ax in range(len(self.sizes)):
            num = (1 - g) * num + g * num.sum(ax, keepdims=True)
            den = (1 - g) * den + g * den.sum(ax, keepdims=True)
        num, den = num.ravel(), den.ravel()
        num[s] -= v                                   # a context never predicts itself
        den[s] -= 1.0
        self.pred = np.where(den > 1e-10, num / np.maximum(den, 1e-300), E_MAX)

    def residual(self, c, q, p, pred=None, w=1.0):
        """A calibration reply at a context nobody had paid for: its drift minus the prediction.
        q and pred are the surrogate's answer and the prediction when the request was made (else
        now). Order-free: one reply shows one option order, so the drift is replaced by its certified
        bound from that order alone -- an upper bound, which keeps the margin valid (conservative)."""
        pred = float(self.pred[int(c)]) if pred is None else pred
        if pred < E_MAX:
            if self.rotations:
                m = np.asarray(p) / N_ACT + (N_ACT - 1) / N_ACT * PMIN
                q = np.atleast_2d(q)[0]
                d = float((q * (np.log(q) - np.log(m))).sum())
            else:
                d = float(kl(q, p)[0])
            if self.aci is not None and self.aci_mode == "cal":
                qa = float(self._quantile(self.a_t)[0])
                # no score only while even the target level has too few residuals; past that an
                # infinite quantile covers (err 0), else a level below 1 / (m + 1) would never move
                if np.isfinite(qa) or self.a_t <= 0 or np.isfinite(self._quantile(self.alpha / 2)[0]):
                    err = float(d - pred > qa)
                    self.aci_err.append(err)
                    self.a_t += self.aci * (self.alpha / 2 - err)
            self.res.append(d - pred)
            self.res_w.append(float(w))
            self.res_c.append(int(c))
            self.res_i.append(self.res_n)
            self.res_n += 1

    def spent(self, err, level):
        """Delayed feedback for one spent estimated charge, made at nominal level `level`: did the
        true drift exceed it? The scale moves so that spent charges miss as often as their levels."""
        self.aci_err.append(float(err))
        self.a_t += self.aci * (level - float(err))

    def _quantile(self, alpha):
        """The conformal (1 - alpha) quantile of the residuals; inf when there are too few for it."""
        alpha = np.atleast_1d(np.asarray(alpha, float))
        r = np.sort(np.fromiter(self.res, float)) if self.res else np.zeros(0)
        m = r.size
        k = np.ceil((m + 1) * (1 - alpha)).astype(np.int64)
        return np.where((k <= m) & (alpha > 0), r[np.clip(k - 1, 0, max(m - 1, 0))] if m else np.inf, np.inf)

    def _wquantile(self, c, alpha):
        """Weighted conformal (1 - alpha) quantile at each context in c: the residuals weighted as above,
        the test point weighing 1 with its mass at +inf (covariate-shift and non-exchangeable split
        conformal); equal weights give _quantile."""
        c, alpha = np.atleast_1d(c), np.atleast_1d(np.asarray(alpha, float))
        if not self.res:
            return np.full(c.size, np.inf)
        r = np.fromiter(self.res, float)
        o = np.argsort(r, kind="stable")
        w = np.ones((c.size, r.size))
        if self.w_test is not None:
            w = w * np.fromiter(self.res_w, float)[None, :]
        if self.wtau:
            h = (self.parts[c][:, None, :] != self.parts[np.fromiter(self.res_c, np.int64)][None, :, :]).sum(2)
            w = w * np.exp(-h / self.wtau)
        if self.wdecay:
            w = w * self.wdecay ** (self.res_n - 1 - np.fromiter(self.res_i, np.int64))[None, :]
        if self.ev is not None:
            w = w * (self.ev[c][:, None] == self.ev[np.fromiter(self.res_c, np.int64)][None, :])
        w = w[:, o]
        wt = 1.0 if self.w_test is None else self.w_test
        ok = np.cumsum(w, 1) / (w.sum(1, keepdims=True) + wt) >= (1 - alpha)[:, None] - 1e-12
        return np.where(ok.any(1) & (alpha > 0), r[o][ok.argmax(1)], np.inf)

    def charge_at(self, c, alpha):
        """Risk mode: exact where seen; else prediction + the conformal (1 - alpha) quantile of the
        residuals, or E_MAX when there are too few residuals for that level."""
        c, alpha = np.atleast_1d(c), np.broadcast_to(alpha, np.shape(np.atleast_1d(c)))
        if self.aci is not None:
            alpha = alpha * (self.a_t / (self.alpha / 2))
        q = (self._wquantile(c, alpha) if (self.wtau or self.wdecay or self.ev is not None or self.w_test is not None)
             else self._quantile(alpha))
        est = np.clip(self.pred[c] + q, 0.0, E_MAX)
        return np.array([self.exact.get(int(x), e) for x, e in zip(c, est)])

    def _conformal(self, sur):
        if not self.train:
            return
        tc = np.array([x for x, _ in self.train])
        td = kl(sur(tc), np.vstack([p for _, p in self.train]))
        tot, cnt = np.zeros(self.n_ctx), np.zeros(self.n_ctx)
        np.add.at(tot, tc, td); np.add.at(cnt, tc, 1.0)
        w = self.K @ cnt
        pred = np.where(w > 0, (self.K @ tot) / np.maximum(w, 1e-300), E_MAX)
        self.pred = pred
        if self.bound == "plugin":
            self.charge = np.clip(pred, 0.0, E_MAX)
            return
        m = len(self.cal)
        if self.bound == "crc":
            self._risk_control(sur, pred)
            return
        k = int(np.ceil((m + 1) * (1 - self.alpha)))
        if k > m:
            self.q_hat = np.inf
            self.charge = np.full(self.n_ctx, E_MAX)
            return
        cc = np.array([x for x, _ in self.cal])
        cd = kl(sur(cc), np.vstack([p for _, p in self.cal]))
        self.q_hat = float(np.sort(cd - pred[cc])[k - 1])
        self.charge = np.clip(pred + self.q_hat, 0.0, E_MAX)

    def _risk_control(self, sur, pred):
        m = len(self.cal)
        if m == 0:
            return
        eps = self.delta * self.eta
        cc = np.array([x for x, _ in self.cal])
        cd = kl(sur(cc), np.vstack([p for _, p in self.cal]))
        lam = np.linspace(0.0, E_MAX, 922)
        charged = np.minimum(pred[cc][None, :] + lam[:, None], E_MAX)
        risk = (np.maximum(cd[None, :] - charged, 0.0) - eps * charged).mean(1)
        ok = (m / (m + 1)) * risk + E_MAX / (m + 1) <= 0.0
        if not ok.any():                      # fewer than ~1/eps calibration replies yet
            self.q_hat = np.inf
            self.charge = np.full(self.n_ctx, E_MAX)
            return
        self.q_hat = float(lam[np.argmax(ok)])
        self.charge = np.clip(pred + self.q_hat, 0.0, E_MAX)

    def __call__(self, c):
        if self.novel:
            return self.charge[np.atleast_1d(c)]
        return np.array([self.exact.get(int(x), E_MAX) for x in np.atleast_1d(c)])

    def is_exact(self, c):
        return np.array([int(x) in self.exact for x in np.atleast_1d(c)])


def revise_draw(rng, q, p, a):
    """The acceptance step of speculative sampling: keep action a ~ q with probability min(1, p(a)/q(a)), else draw from
    (p - q)+. The result is distributed as p, and differs from a with probability TV(q, p)."""
    if rng.random() * q[a] <= p[a]:
        return a
    r = np.maximum(p - q, 0.0)
    return int(rng.choice(len(p), p=r / r.sum()))


def sharpen(q, T):
    """q ** (1 / T), renormalised and floored like every served answer."""
    z = np.log(np.atleast_2d(q)) / T
    q = np.exp(z - z.max(1, keepdims=True))
    q = np.maximum(q / q.sum(1, keepdims=True), FLOOR)
    return q / q.sum(1, keepdims=True)


class Tempered:
    """Post hoc (round 8): the surrogate as served, its answer sharpened to q ** (1 / T). The surrogate is fitted
    to the replies by KL(p || q), which spreads its mass over every action the model might take, but each
    decision is charged KL(q || p), which the chain rule ties to the trajectory and which punishes mass where the
    model has almost none. At every refit T is the value on GRID with the lowest mean KL(q_T || p) over the
    replies that arrived at contexts nobody had asked about yet, each scored against the surrogate's answer of
    that moment, so out of sample. local (PARITY's risk charges only): sharpen only at contexts where the kernel
    average of that out-of-sample gain, over the replied contexts near them, says it lowers the drift."""
    GRID = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12)

    def __init__(self, base, K=None, window=400, first=20):
        self.base, self.K, self.window, self.first = base, K, window, first
        self.T, self.sel = 1.0, None
        self.oc, self.oq, self.op = deque(maxlen=window), deque(maxlen=window), deque(maxlen=window)

    def observe(self, c, p):
        self.base.observe(c, p)

    def record(self, c, p):
        self.oc.append(int(c))
        self.oq.append(self.base(np.array([c]))[0])
        self.op.append(np.asarray(p))

    def fit(self):
        if hasattr(self.base, "fit"):
            self.base.fit()
        if len(self.oc) < self.first:
            return
        Q, Pm = np.array(self.oq), np.array(self.op)
        loss = [kl(sharpen(Q, T), Pm).mean() for T in self.GRID]
        self.T = self.GRID[int(np.argmin(loss))]
        if self.K is not None and self.T < 1.0:
            gain = kl(sharpen(Q, self.T), Pm) - kl(Q, Pm)
            w = self.K[:, np.fromiter(self.oc, np.int64)]
            den = w.sum(1)
            self.sel = np.where(den > 0, (w @ gain) / np.maximum(den, 1e-300) < 0, True)

    def __call__(self, c):
        q = self.base(c)
        if self.T == 1.0:
            return q
        qs = sharpen(q, self.T)
        if self.sel is None:
            return qs
        return np.where(self.sel[np.atleast_1d(c)][:, None], qs, q)


class Run:
    """policy: parity | parity_nocap | cascade | view_lod | round_robin | surrogate_only | reference

    parity_nocap is PARITY with its ledger switched off (the same salience x drift priority, no
    admission test, no mandatory requests); the cap is still what drift is measured against.
    cascade is the LLM-cascade rule (FrugalGPT and its successors): escalate the decisions whose
    surrogate is least confident (lowest top probability) until the call budget is spent."""

    def __init__(self, n, policy, P, latency, seed=0, cap=10.0, surrogate="distilled", util=0.9,
                 calib_calls=60, refit_every=40, novel=False, bound="worst", alpha=0.1, explore=0.1,
                 delta=0.05, eta=0.25, small=None, scenario=None, rehearse=0.0, max_wait=None, rotations=None,
                 far_salience=FAR_SALIENCE, prune=False, cal_adapt=False, rehearse_orders=False,
                 cal_at_request=True, aci=None, cache=False, fill=False, aci_mode="cal",
                 spill=False, debit=False, tau=0.5, wtau=None, wdecay=None, value="charge", strict=False, strata=False,
                 oracle=False, serve="fwd", serve_local=False, prefetch=None, ahead_value=False, cal_target=0.0, flat=False,
                 revise=None, rev_aware=False, count_cap=None, kernel="dense", adapt=None, visit=None):
        self.ledger = policy != "parity_nocap"
        policy = "parity" if policy == "parity_nocap" else policy
        self.n, self.policy, self.P, self.cap = n, policy, P, cap
        # small = (P, latency) of a second, cheaper model: a three-option menu per decision
        self.small = small is not None
        self.P15 = small[0] if small else None
        self.cost15 = float(np.mean(small[1]) / np.mean(latency)) if small else 1.0
        self.probed = set()
        # rehearsal: this share of the call budget asks the model about contexts nobody is in yet
        # but that are one factor away from where the crowd is (see _rehearse)
        self.rehearse, self.rtokens, self.rehearsing = rehearse, 0.0, set()
        self.probe_q = deque()
        self.rng = np.random.default_rng(seed)
        self.scn = station if scenario is None else scenario
        assert self.scn.N_ACT == N_ACT
        self.st = self.scn.World(n, np.random.default_rng(seed + 1))
        assert rotations is None or not (novel or small), "the order-free reference is for the plain ledger"
        self.risk = bound == "risk" and not novel
        assert not (self.risk and small), "risk charges: no small model"
        # P is the reference drift is measured against; with rotations it must be their mean
        self.server = Server(P, latency, np.random.default_rng(seed + 2), small, rotations,
                             np.random.default_rng(seed + 3) if rotations is not None else None)
        self.rate = util / float(np.mean(latency))            # calls per second the model sustains
        self.tokens = 0.0
        self.ctokens = 0.0                                    # risk: calibration's own budget
        self.spill = spill                                    # risk: calibration budget it cannot hold -> main
        self.value = value                                    # risk: rank optional requests by charge or expected drift
        self.debit = debit                                    # a held agent's request is paid from the budget
        self.cal_adapt = cal_adapt                            # risk: size the calibration share by its value
        self.rehearse_orders = rehearse_orders and rotations is not None
        self.explore_eff = explore if cal_adapt else None
        self.sur = {"distilled": Distilled, "pairwise": Pairwise}.get(surrogate, Marginal)(scn=self.scn)
        self.drift = DriftBound(novel, bound, alpha, tau=tau, delta=delta, eta=eta, scn=self.scn, wtau=wtau, wdecay=wdecay, strata=strata, rotations=rotations is not None,
                                aci=aci, aci_mode=aci_mode, kernel=kernel)
        # post hoc (round 8): the surrogate served sharpened (every policy alike), or sharpened where PARITY's
        # kernel says it pays (serve_local, risk charges only)
        if serve == "sharp":
            assert not serve_local or self.risk, "local sharpening uses the risk charges' kernel"
            self.sur = Tempered(self.sur, K=self.drift.K if serve_local else None)
        # post hoc (round 8): rehearsal and fill first ask where the people here will be after the clock-driven
        # changes the world forecasts (an alarm, a boarding call, a train time), at these horizons in seconds
        self.prefetch = tuple(prefetch) if prefetch else ()
        # post hoc (round 9), PARITY only: ahead_value ranks the contexts asked ahead by people x predicted drift (its kernel)
        # rather than by people; cal_target = beta draws calibration requests from (1 - beta) uniform + beta in proportion to
        # predicted drift, the margin reweighted by the known sampling ratio; flat drops the viewer's salience from the priority
        self.ahead_value = ahead_value and self.risk
        self.cal_target = cal_target if self.risk else 0.0
        if self.cal_target > 0:
            self.drift.w_test = 1.0 / (1.0 - self.cal_target)
        self.flat = flat
        # post hoc (round 10), every policy alike: a surrogate decision is speculative. When the model's answer at its
        # context lands within `revise` seconds and the person is still carrying it out, the action is kept with
        # probability min(1, p(a)/q(a)) and otherwise redrawn from (p - q)+, so the decision is a draw from the model's
        # answer (the coupling of speculative sampling); it is then a model decision (drift 0, the stretch ends), and
        # a changed action restarts at the reply, which is counted as delay
        self.revise = revise
        # PARITY only: a call is priced by every charge its answer would remove from the ledgers -- the decisions
        # coming up at its context and those already made there that it would revise ("ledger": a revision ends the
        # stretch, so it removes the agent's whole ledger, not just that decision's charge)
        self.rev_aware = rev_aware and bool(revise) and policy in ("parity", "cascade")
        self.rev_ledger = rev_aware == "ledger"
        self.rev, self.rev_by, self.rev_log, self._sur_now = {}, {}, deque(), []
        self.rev_rng = np.random.default_rng(seed + 4)
        self.spent_at = {}                  # aci "spent": context -> (surrogate answer, charge, level) awaiting a reply
        # risk control runs a stretch that holds any estimated charge to cap / (1 + eta), leaving
        # room for the under-charge; a stretch charged only E_MAX (exact upper bounds, which
        # cannot under-charge) still runs to the cap -- else before calibration nothing fits
        self.cap_eff = cap / (1 + eta) if novel and bound == "crc" else cap
        # novel contexts: this share of the call budget goes to uniformly random decisions, whose
        # replies calibrate the conformal margin (and still serve those decisions)
        self.explore = explore if (novel and bound in ("conformal", "crc")) or self.risk else 0.0
        self.alpha_tot = alpha
        self.R = np.full(n, alpha)                            # risk: budget left in this stretch
        self.calib_req = set()
        # risk: a calibration residual is taken against the surrogate and prediction as they were
        # when the request was made, at a context unseen THEN -- the same draw a charged decision
        # is. Requiring the context to be unseen when the reply lands instead drops the busy
        # contexts (another request answers them first), exactly where most charges fall, and the
        # Llama museum under-charged 18% of estimated decisions at a 10% level (cal_at_request=False)
        self.cal_at_request, self.cal_snap = cal_at_request, {}
        self.refit_every, self.seen = refit_every, 0
        self.L = np.zeros(n)                                  # charged ledger
        self.D = np.zeros(n)                                  # true drift since last LLM decision
        self.nsur = np.zeros(n, np.int64)                     # surrogate decisions in this stretch
        self.Ls = np.zeros(n)                                 # the estimated (non-E_MAX) part of L
        self.over = np.zeros(n, bool)                         # true drift passed the cap in it
        self.forced_in = np.zeros(n, bool)                    # a forced decision happened in it (diagnostic only)
        self.gen_seen = self.st.gen.copy()
        self.inflight = np.zeros(n, bool)
        self.pending = {}                                     # agent -> (ctx, p, generation)
        self.stalled = set()                                  # agents waiting for the model
        self.must_req = set()                                 # agents whose request was mandatory
        if prune:
            self.server.live = self._live
            self.server.prio = self._prio
        # bounded wait: an agent the ledger holds for the model waits at most max_wait seconds,
        # then decides by the surrogate anyway and the overflow is counted (forced), not hidden --
        # waiting is itself a departure from the reference, which the drift accounting cannot see
        self.max_wait = max_wait
        # post hoc (strict): no request may run the budget into debt -- a held agent's request and a
        # mandatory one wait for a whole token like any other, so total model time stays within B
        self.strict = strict
        self.wait_from = np.full(n, -1, np.int64)
        self.req_gen = {}                                     # generation each request was made for
        self.ndec = np.zeros(n, np.int64)                     # decisions made per slot
        self.req_dec = {}                                     # which decision each request is for
        self.req_ctx = {}                                     # the context each request asks about
        self.late = 0
        self.rr = 0
        self.stats = dict(llm=0, sur=0, stale=0, stall=0, overrun=0, kl=0.0, kl_view=0.0, dmax=0.0,
                          over_cap=0, over_ref=0, agent_s=0, view_s=0, calib=0, covered=0, stretches=0, overflowed=0, overflowed_unforced=0, stretches_forced=0, est=0, est_miss=0,
                          small=0, probes=0, rehearsals=0, forced=0, cached=0, fills=0, est_level=0.0, look=0, look_level=0.0, look_miss=0,
                          revised=0, switched=0, rev_delay=0.0, kl_revised=0.0)
        self.dmax_t = []
        self.kl_t, self.agent_s_t = [], []                   # cumulative drift and agent-seconds, per second
        # record only: each person's drift and seconds present (their drift rate, a tail measure not tied to the
        # cap), and how often each context is met (the crowd's situations, against the reference crowd's)
        self.pd, self.pt, self.person_rates = np.zeros(n), np.zeros(n), []
        self.stretch_D = []                                  # record only: true drift of every closed stretch
        self.ctx_count = np.zeros(self.scn.N_CTX)
        # record only (round 10): the law each decision was drawn from, summed per context (the model's answer for a
        # model, cached or revised decision, the served surrogate's otherwise), against the model's: crowd fidelity
        self.law_sum = np.zeros((self.scn.N_CTX, N_ACT))
        # upper bound (post hoc): charges are the true drift of the surrogate in use, read from the table; for
        # cascade, the decisions with the largest true drift are escalated first
        self.oracle = oracle
        # post hoc baseline (round 14): every surrogate decision is charged cap / count_cap, so the ledger allows
        # count_cap of them per stretch -- periodic restoration by counting, with no prediction and no margin
        self.count_cap = count_cap
        # post hoc (round 16): pay for the guarantee only while it binds. The calibration and rehearsal shares scale with
        # the ledger's smoothed mandatory demand, from adapt (calibration) and 0 (rehearsal) to their full values
        self.adapt, self.bind, self.must_n, self.rh_now = adapt, 1.0, 0, rehearse
        # post hoc (round 24): a second, per-person ledger that drains visit[0] nats a second, holds at most visit[1] and
        # never empties at a model decision, so the charge of any interval of a visit stays within depth + rate x length
        self.vrate, self.vcap = visit if visit else (0.0, np.inf)
        self.V = np.zeros(n)
        self.far = far_salience
        # cache: a decision at a context the model has answered is drawn from that answer (the
        # reference itself, so it drifts 0 and ends the stretch like a model decision), and no
        # request is made for it; every policy gets it. Plain reference only (one reply is the
        # whole answer there)
        self.cache = cache and rotations is None and not small
        # fill: tokens a policy leaves unspent buy replies next to the crowd's contexts
        self.fill = fill
        self.looked = {}                    # agent -> the decision it was last looked at for (first-look stats)
        self.looks = []                     # (second, missed, level) of each first look, for coverage over time
        # nearly all drift comes in the first minute (every agent deciding at once, the surrogate
        # trained on a 60-reply warm-up), so drift is also reported from here on, in steady state
        self.steady_from, self.kl_at, self.agent_s_at = 300, None, None
        if policy not in ("reference",):
            # a warm-up batch so the surrogate and the drift bound start from something
            c = self.st.context(0)[self.rng.choice(n, min(calib_calls, n), replace=False)]
            for x in c:
                if rotations is None:
                    self._learn(x, P[x])
                else:                               # asked like any call: in a random order
                    r = int(self.server.rot_rng.integers(len(rotations)))
                    self._learn(x, rotations[r][x], rot=r)
            self.stats["calib"] = len(c)
            self._refit()

    # -- learning from replies --------------------------------------------------------
    def _learn(self, c, p, calib=False, rot=-1):
        self.sur.observe(c, p)
        self.drift.observe(c, p, calib, rot)
        self.seen += 1

    def _refit(self):
        if hasattr(self.sur, "fit"):
            self.sur.fit()
        self.drift.refresh(self.sur)

    def _close(self, idx):
        """End the stretches of these slots: an LLM decision, or a new person in the slot (who
        starts with a clean ledger -- the last person's drift is not theirs)."""
        idx = np.atleast_1d(idx)
        had = idx[self.nsur[idx] > 0]
        self.stats["stretches"] += int(had.size)
        self.stats["overflowed"] += int(self.over[had].sum())
        self.stats["overflowed_unforced"] += int((self.over[had] & ~self.forced_in[had]).sum())
        self.stretch_D.extend(self.D[had].tolist())
        self.stats["stretches_forced"] += int(self.forced_in[had].sum())
        self.L[idx] = 0.0; self.Ls[idx] = 0.0; self.D[idx] = 0.0; self.nsur[idx] = 0; self.over[idx] = False
        self.forced_in[idx] = False
        self.R[idx] = self.alpha_tot
        self.wait_from[idx] = -1

    def _person_done(self, idx):
        idx = np.atleast_1d(idx)
        ok = idx[self.pt[idx] >= 60]
        self.person_rates.extend((self.pd[ok] / (self.pt[ok] / 3600.0)).tolist())
        self.pd[idx] = 0.0
        self.pt[idx] = 0.0

    def _respawned(self):
        new = np.flatnonzero(self.st.gen != self.gen_seen)
        if new.size:
            self._person_done(new)
            self._close(new)
            self.V[new] = 0.0
            self.gen_seen[new] = self.st.gen[new]

    def _live(self, agent, ctx, model, start):
        """Checked when a request reaches the model, not when it was queued: a reply is worth the
        model's time only if the decision it was asked for has not been made (same person, same
        decision number) and either the agent is or will be held for it, or it can land before the
        decision. A dropped request costs no model time and its token is refunded."""
        if agent < 0 or model != 0 or agent in self.calib_req or (self.revise and int(ctx) in self.rev_by):
            return True
        ok = (self.req_gen.get(agent, -1) == int(self.st.gen[agent]) and self.req_dec.get(agent, -1) == int(self.ndec[agent])
              and (agent in self.stalled or agent in self.must_req
                   or self.st.busy_until[agent] >= start + float(self.server.lat[0].mean())))
        if not ok:
            self.inflight[agent] = False
            self.must_req.discard(agent)
            self.tokens += 1
        return ok

    def _size_calibration(self, cand, xhat, must):
        """The calibration share for the next second: the most it may take (explore), times how
        much an estimated charge saves over the worst case at the unseen contexts coming up (1 -
        mean estimate / E_MAX), times how many of the coming decisions are at unseen contexts (full
        at 10%). Not the mandatory share: estimated charges that work make fewer agents mandatory,
        and calibration would be cut exactly when it pays. Until 20 residuals exist the value is
        unknown, so the full share goes to calibration whenever unseen contexts are coming."""
        un = ~np.isin(xhat, list(self.drift.p))
        if len(self.drift.res) < 20:
            self.explore_eff = self.explore * min(1.0, float(un.mean()) / 0.1)
            return
        # judged at the first level (alpha/2), not each agent's remaining budget: an agent whose
        # level needs more residuals than exist is charged E_MAX, and that is when more pay most
        v = 1.0 - (float(self.drift.charge_at(xhat[un], self.alpha_tot / 2).mean()) / E_MAX if un.any() else 1.0)
        self.explore_eff = self.explore * max(v, 0.0) * min(1.0, float(un.mean()) / 0.1)

    def _prio(self, agent, model):
        """Which queued request the model serves next: calibration, then agents already held,
        then mandatory requests, then the rest (each class first come, first served)."""
        if agent < 0 or model != 0:
            return 3
        return 0 if agent in self.calib_req else 1 if agent in self.stalled else 2 if agent in self.must_req else 3

    def _charge(self, i, c):
        """What agent(s) i are charged for a surrogate decision at c: in risk mode the level is half
        of the risk budget the agent has left in this stretch."""
        if self.oracle:
            c = np.atleast_1d(c)
            return kl(self.sur(c), self.P[c])
        if self.count_cap:
            return np.full(np.atleast_1d(c).shape, self.cap / self.count_cap * (1 - 1e-9))
        if self.risk:
            return self.drift.charge_at(c, self.R[np.atleast_1d(i)] / 2)
        return self.drift(c)

    def _limit(self, i, e):
        """The ledger limit a surrogate decision charged e must fit under."""
        est = (np.asarray(e) < E_MAX) | (self.Ls[i] > 0)
        return np.where(est, self.cap_eff, self.cap)

    # -- one second ----------------------------------------------------------------------
    def salience(self, step):
        view = (step // VIEW_PERIOD) % self.scn.N_Z
        return np.where(self.st.zone == view, 1.0, self.far)

    def step(self, t):
        st = self.st
        st.tick(t)
        self._respawned()
        if self.vrate:
            np.maximum(self.V - self.vrate, 0.0, out=self.V)
        for agent, c, p, model, rot in self.server.poll(t):
            if model == 1:
                # the small model's answer: learned for its drift, and a decision if one asked
                self.drift.observe_small(c, p)
                if agent >= 0:
                    self.inflight[agent] = False
                    if self.req_dec.get(agent, -1) == self.ndec[agent]:
                        self.pending[agent] = (c, p, self.req_gen.get(agent, -1), 1)
                    else:
                        self.late += 1
                continue
            if agent < 0:
                self.rehearsing.discard(c)    # a rehearsal: learned from, no decision waits for it
            else:
                self.inflight[agent] = False
                self.must_req.discard(agent)
                if self.req_dec.get(agent, -1) == self.ndec[agent]:
                    self.pending[agent] = (c, p, self.req_gen.get(agent, -1), 0)
                else:
                    self.late += 1            # the decision it was for has already been made
            if self.small and c not in self.drift.p15 and c not in self.probed:
                # a probe: the small model at a context the LLM has now answered makes the small
                # model's drift there exact, so the scheduler knows where it can stand in. Probes
                # wait for budget no decision wanted (_probe): paid into debt, even 30 of them
                # cost ~13% more drift, all of it in the first minute, when every call is worth
                # most (the surrogate is untrained and every agent is deciding)
                self.probed.add(c)
                self.probe_q.append(c)
            fresh = c not in self.drift.p
            for q0, e0, lev in self.spent_at.pop(int(c), ()):
                self.drift.spent(float(kl(q0, p)[0]) > e0 + 1e-12, lev)
            calib = agent in self.calib_req
            snap = self.cal_snap.pop(agent, None) if calib else None
            if self.risk and calib and self.cal_at_request:
                if snap is not None and snap[0] == c:
                    self.drift.residual(c, snap[1], p, pred=snap[2], w=snap[3])
            elif self.risk and calib and fresh:
                self.drift.residual(c, self.sur(c)[0], p)
            self.calib_req.discard(agent)
            if fresh and isinstance(self.sur, Tempered):
                self.sur.record(c, p)
            self._learn(c, p, calib, rot)
            if self.seen % self.refit_every == 0:
                self._refit()
            elif self.drift.rotations:
                self.drift.exact[c] = self.drift.certify(c, self.sur(c))   # each new order tightens it
            elif fresh and not self.drift.novel:
                self.drift.exact[c] = float(kl(self.sur(c), p)[0])
            if self.revise and model == 0:
                self._revise_at(int(c), p, t)

        if self.revise:
            while self.rev_log and self.rev_log[0][0] < t - self.revise:
                t0, i, c = self.rev_log.popleft()
                s = self.rev_by.get(c)
                info = self.rev.get(i)
                if s is not None and not (info is not None and info[1] == c and info[0] > t0):
                    s.discard(i)
                    if not s:
                        del self.rev_by[c]
        dec = np.flatnonzero(st.busy_until <= t)
        if dec.size:
            x = st.context(t, dec)
            np.add.at(self.ctx_count, x, 1)
            acts, go = [], []
            for i, c in zip(dec, x):
                a = self._decide(int(i), int(c), t)
                if a is not None:
                    acts.append(a); go.append(i)
            if go:
                if self.revise:
                    snaps = [(i, st.snap(i), int(st.gen[i])) for i, *_ in self._sur_now]
                st.apply(np.array(go), np.array(acts), t)
                if self.revise:
                    for (i, c, q, a, d, view, e), (_, sn, g) in zip(self._sur_now, snaps):
                        self.rev[i] = (t, c, q, a, d, view, (sn, st.snap(i)), g, int(self.ndec[i]), e)
                        self.rev_by.setdefault(c, set()).add(i)
                        self.rev_log.append((t, i, c))
                self._respawned()
            self._sur_now = []
        self._schedule(t)
        if self.fill and self.policy not in ("reference", "surrogate_only"):
            self._fill(t)
        if t == self.steady_from:
            self.kl_at, self.agent_s_at = self.stats["kl"], self.stats["agent_s"]
        self.stats["agent_s"] += st.present()
        self.pt += st.inside if hasattr(st, "inside") else 1
        self.stats["view_s"] += int((self.salience(t) == 1.0).sum())
        self.stats["dmax"] = max(self.stats["dmax"], float(self.D.max()))
        self.stats["over_cap"] += int((self.D > self.cap + 1e-9).sum())
        self.stats["over_ref"] += int((self.D > REF_CAP + 1e-9).sum())
        self.dmax_t.append(float(self.D.max()))
        self.kl_t.append(self.stats["kl"])
        self.agent_s_t.append(self.stats["agent_s"])

    def _decide(self, i, c, t):
        P, rng = self.P, self.rng
        if self.policy == "reference":
            self.stats["llm"] += 1
            return int(rng.choice(N_ACT, p=P[c]))
        rep = self.pending.pop(i, None)
        if rep is not None and rep[2] != self.st.gen[i]:
            rep = None                         # asked for the person who used to be in this slot
            self.stats["stale"] += 1
        if rep is not None and rep[0] == c and rep[3] == 0:
            self.stats["llm"] += 1
            self._close(i)
            self.stalled.discard(i)
            self.ndec[i] += 1
            self.law_sum[c] += rep[1]
            return int(rng.choice(N_ACT, p=rep[1]))
        if rep is not None and rep[0] == c and rep[3] == 1:
            # a small-model decision: not a reset, charged its drift from the LLM like any other
            e = float(self.drift.small_charge(c)[0])
            if self.policy != "parity" or not self.ledger or self.L[i] + e <= self.cap:
                d = float(kl(rep[1], P[c])[0])
                self.L[i] += e
                self.D[i] += d
                self.nsur[i] += 1
                self.over[i] |= self.D[i] > self.cap + 1e-9
                self.stats["small"] += 1
                self.wait_from[i] = -1
                self.stats["kl"] += d
                self.pd[i] += d
                if self.salience(t)[i] == 1.0:
                    self.stats["kl_view"] += d
                self.stalled.discard(i)
                self.ndec[i] += 1
                return int(rng.choice(N_ACT, p=rep[1]))
            rep = None
        if rep is not None:
            # the reply answers a situation the agent is no longer in (the queue changed while it
            # was on its way); acting on it would be drift nobody charged, so it is discarded
            self.stats["stale"] += 1
        if self.cache and int(c) in self.drift.p:
            self.stats["cached"] += 1
            self._close(i)
            self.stalled.discard(i)
            self.ndec[i] += 1
            self.law_sum[c] += self.drift.p[int(c)]
            return int(rng.choice(N_ACT, p=self.drift.p[int(c)]))
        e = float(self._charge(np.array([i]), np.array([c]))[0])
        if self.risk and int(c) not in self.drift.exact:
            # measured only: the first look at each decision at an unseen context, admitted or not --
            # where split conformal promises its level (admission then selects among these)
            key = (int(self.st.gen[i]), int(self.ndec[i]))
            if self.looked.get(i) != key:
                self.looked[i] = key
                lev = self.R[i] / 2 * (self.drift.a_t / (self.drift.alpha / 2) if self.drift.aci is not None else 1.0)
                self.stats["look"] += 1
                self.stats["look_level"] += lev
                miss = float(kl(self.sur(c), P[c])[0]) > e + 1e-12
                self.stats["look_miss"] += int(miss)
                if e < E_MAX:
                    self.looks.append((t, miss, lev))
        held = self.policy == "parity" and self.ledger and (self.L[i] + e > self._limit(i, e) or self.V[i] + e > self.vcap)
        if (self.policy == "cascade" and self.max_wait is not None and self.inflight[i]
                and self.req_ctx.get(int(i)) == int(c) and self.req_dec.get(int(i), -1) == int(self.ndec[i])
                and self.req_gen.get(int(i), -1) == int(self.st.gen[i])):
            # post hoc baseline (cascade with a hold): the agent waits for the reply cascade already
            # asked for at this very decision, at most max_wait seconds, instead of using the surrogate
            held = True
        if held and self.wait_from[i] < 0:
            self.wait_from[i] = t
        if held and self.max_wait is not None and t - self.wait_from[i] >= self.max_wait:
            held = False
            self.stats["forced"] += 1
            self.forced_in[i] = True
            gone = self.server.cancel(i)       # nobody will wait for that reply any more
            if gone:
                self.inflight[i] = False
                self.tokens += gone            # the model never spent the time
        if held:
            # the ledger cannot absorb another surrogate decision: wait for the model
            self.st.busy_until[i] = t + 1
            self.stats["stall"] += 1
            self.stalled.add(i)
            if not self.inflight[i] and not (self.strict and self.tokens < 1):
                self.server.submit(i, c, t)
                self.req_gen[i] = int(self.st.gen[i])
                self.req_dec[i] = int(self.ndec[i])
                self.inflight[i] = True
                self.stats["overrun"] += 1
                if self.debit:
                    # post hoc: as frozen, this request was free (and a forced release refunded it),
                    # so held agents bought model time beyond the budget every other policy has
                    self.tokens -= 1
            return None
        q = self.sur(c)[0]
        d = float(kl(q, P[c])[0])
        self.L[i] += e
        self.V[i] += e
        if e < E_MAX:
            self.Ls[i] += e
        if self.risk and e < E_MAX and int(c) not in self.drift.exact:
            self.stats["est_level"] += self.R[i] / 2 * (self.drift.a_t / (self.drift.alpha / 2) if self.drift.aci is not None else 1.0)
            if self.drift.aci is not None and self.drift.aci_mode == "spent":
                self.spent_at.setdefault(int(c), []).append((q, e, self.R[i] / 2))
            self.R[i] /= 2                     # this estimated charge spent half the budget left
            self.stats["est"] += 1
            self.stats["est_miss"] += int(d > e + 1e-12)
        elif (self.risk and self.drift.aci is not None and self.drift.aci_mode == "spent" and int(c) not in self.drift.exact
              and np.isfinite(self.drift._quantile(self.drift.alpha / 2)[0])
              and not np.isfinite(self.drift._quantile(self.R[i] / 2 * self.drift.a_t / (self.drift.alpha / 2))[0])):
            # the level is below what the residuals can resolve: the charge is E_MAX, which covers --
            # scored so (as adaptive conformal inference scores an infinite set), or the level could
            # never climb back
            self.drift.spent(0.0, self.R[i] / 2)
        self.D[i] += d
        self.nsur[i] += 1
        self.over[i] |= self.D[i] > self.cap + 1e-9
        self.wait_from[i] = -1
        self.stats["covered"] += int(d <= e + 1e-12)
        self.stats["sur"] += 1
        self.stats["kl"] += d
        self.pd[i] += d
        if self.salience(t)[i] == 1.0:
            self.stats["kl_view"] += d
        self.ndec[i] += 1
        a = int(rng.choice(N_ACT, p=q))
        self.law_sum[c] += q
        if self.revise:
            self._sur_now.append((i, c, q, a, d, bool(self.salience(t)[i] == 1.0), e))
        return a

    def _revisable_value(self, t, sal):
        """Context -> salience x charge of the surrogate decisions there that an answer asked now could still revise."""
        land = t + self.server.backlog(t) + float(self.server.lat[0].mean())
        out = {}
        for c, s in self.rev_by.items():
            if c in self.drift.p or c in self.rehearsing:
                continue
            v = 0.0
            for i in s:
                info = self.rev.get(i)
                if (info is None or info[1] != c or info[0] + self.revise < land or self.st.busy_until[i] <= land
                        or self.ndec[i] != info[8] or self.st.gen[i] != info[7]):
                    continue
                v += sal[i] * (self.L[i] if self.rev_ledger else min(info[9], E_MAX))
            if v > 0:
                out[c] = v
        return out

    def _revisable_conf(self, t):
        """Context -> cascade's score (1 - confidence) x the decisions there an answer asked now could still revise."""
        return {c: k * (1.0 - float(self.sur(np.array([c]))[0].max())) for c, k in self._revisable_count(t).items()}

    def _revisable_count(self, t):
        """Context -> how many surrogate decisions there an answer asked now could still revise (cascade, post hoc)."""
        land = t + self.server.backlog(t) + float(self.server.lat[0].mean())
        out = {}
        for c, s in self.rev_by.items():
            if c in self.drift.p or c in self.rehearsing:
                continue
            k = 0
            for i in s:
                info = self.rev.get(i)
                if (info is not None and info[1] == c and info[0] + self.revise >= land and self.st.busy_until[i] > land
                        and self.ndec[i] == info[8] and self.st.gen[i] == info[7]):
                    k += 1
            if k:
                out[c] = float(k)
        return out

    def _revise_at(self, c, p, t):
        """The model's answer at c has landed: revise every surrogate decision at c still being carried out."""
        for i in self.rev_by.pop(int(c), ()):
            info = self.rev.get(i)
            if info is None or info[1] != c:
                continue
            t0, _, q, a, d, view, snap, gen, nd, _ = info
            del self.rev[i]
            if t - t0 > self.revise or self.st.gen[i] != gen or self.ndec[i] != nd or not self.st.revisable(i, a, t):
                continue
            self.stats["revised"] += 1
            b = revise_draw(self.rev_rng, q, p, a)
            if b != a:
                self.st.unapply(i, snap[0], snap[1], a, t0)
                self.st.apply(np.array([i]), np.array([b]), t)
                self.stats["switched"] += 1
                self.stats["rev_delay"] += t - t0
            self.law_sum[c] += p - q
            self.stats["kl"] -= d
            self.stats["kl_revised"] += d
            self.pd[i] -= d
            if view:
                self.stats["kl_view"] -= d
            self._close(i)

    def _schedule(self, t):
        if self.policy in ("reference", "surrogate_only"):
            return
        st = self.st
        xs = (self.explore_eff if self.cal_adapt else self.explore) if self.risk else 0.0
        if self.adapt is not None:
            self.bind += (1 - np.exp(-1 / ADAPT_TAU)) * (min(1.0, self.must_n / (ADAPT_Q * self.rate)) - self.bind)
            self.must_n = 0
            xs = self.adapt + (xs - self.adapt) * self.bind
            self.rh_now = self.rehearse * self.bind
        share = 1 - self.rh_now - xs
        self.tokens = min(self.tokens + share * self.rate, 3 * self.rate + 1)
        if self.risk:
            # calibration gets its own slice, which mandatory requests cannot overdraw: else a
            # shift floods the budget with E_MAX-charged requests and the margin never forms
            c = self.ctokens + xs * self.rate
            self.ctokens = min(c, 3 * self.explore * self.rate + 1)
            if self.spill:
                # post hoc: with nothing to calibrate (a cached crowd), the slice fills up and the
                # rest of it was lost; spilled, it goes to the main budget (and so to fill)
                self.tokens = min(self.tokens + c - self.ctokens, 3 * self.rate + 1)
        if self.rehearse > 0:
            self._rehearse(t)
        # people in the ticket queue included: their decision time is estimated from their place
        cand = np.flatnonzero(~self.inflight & (st.busy_until > t))
        cand = np.array([i for i in cand if i not in self.pending], np.int64)
        # aim each reply to land just before its decision: sooner than `earliest` it cannot
        # arrive in time (a wasted call), much later and the prediction goes stale
        earliest = t + self.server.backlog(t) + float(self.server.lat[0].max())
        if cand.size:
            when = st.next_decision_step(t, cand)
            keep = when <= earliest + 3
            cand, when = cand[keep], when[keep]
        if cand.size == 0:
            return
        in_time = when >= earliest
        xhat = st.context(t, cand, *st.next_state(cand), at_step=when)
        if self.cache:
            keep = ~np.isin(xhat, list(self.drift.p))
            cand, when, in_time, xhat = cand[keep], when[keep], in_time[keep], xhat[keep]
            if cand.size == 0:
                return
        if self.small:
            in15 = when >= t + self.server.backlog(t) + float(self.server.lat[1].max())
            if self.policy == "parity":
                self._schedule3(t, cand, xhat, in_time, in15)
                self._probe(t)
                return
            if self.policy == "view_lod":
                # model LOD, the MassLOD idea with models as tiers: the big model for the agents
                # the viewer can see, the small one for the rest, soonest decision first; no ledger
                sal = self.salience(t)[cand]
                near = np.flatnonzero((sal == 1.0) & in_time)
                far = np.flatnonzero((sal < 1.0) & in15)
                for j, m in [(j, 0) for j in near[np.argsort(when[near])]] + [(j, 1) for j in far[np.argsort(when[far])]]:
                    cost = 1.0 if m == 0 else self.cost15
                    if self.tokens < cost:
                        continue
                    self._request(cand[j], xhat[j], t, m)
                    self.tokens -= cost
                return
        if self.policy == "parity":
            # calibration draws on the call budget like any request, except while there is no
            # margin at all: then every surrogate decision costs E_MAX, every agent's next
            # request is mandatory, the budget never recovers, and the margin would never form.
            # A request for a random decision is what breaks that, so it overrides the budget
            # (as a mandatory request does). The calibration set is those decisions only -- not
            # the warm-up at t = 0, whose contexts (everyone just arrived) are unrepresentative.
            uncal = self.drift.novel and not np.isfinite(self.drift.q_hat)
            if self.risk:
                # any upcoming decision at a context nobody has paid for, in time or not: the reply
                # is for measuring the margin (it jumps the queue), serving the decision is a bonus
                pool = np.flatnonzero(~np.isin(xhat, list(self.drift.p))) if self.ctokens >= 1 else []
                cw = 1.0
                if len(pool) and self.cal_target > 0:
                    v = np.minimum(self.drift.pred[xhat[pool]], E_MAX) + 1e-9
                    pr = (1 - self.cal_target) / len(pool) + self.cal_target * v / v.sum()
                    k = int(self.rng.choice(len(pool), p=pr / pr.sum()))
                    j, cw = int(pool[k]), float((1.0 / len(pool)) / pr[k])
                else:
                    j = int(self.rng.choice(pool)) if len(pool) else -1
            elif (self.explore > 0 and (self.tokens >= 1 or uncal) and in_time.any()
                    and (uncal or self.rng.random() < self.explore)):
                j = int(self.rng.choice(np.flatnonzero(in_time)))
            else:
                j = -1
            if j >= 0:
                self.server.submit(cand[j], xhat[j], t, front=self.risk)
                self.req_gen[int(cand[j])] = int(self.st.gen[cand[j]])
                self.req_dec[int(cand[j])] = int(self.ndec[cand[j]])
                self.inflight[cand[j]] = True
                self.calib_req.add(int(cand[j]))
                if self.risk:
                    self.cal_snap[int(cand[j])] = (int(xhat[j]), self.sur(xhat[j])[0], float(self.drift.pred[xhat[j]]), cw)
                    self.ctokens -= 1
                else:
                    self.tokens -= 1
                keep = np.arange(len(cand)) != j
                cand, when, in_time, xhat = cand[keep], when[keep], in_time[keep], xhat[keep]
                if cand.size == 0:
                    return
            e = self._charge(cand, xhat)
            # an agent whose ledger cannot take its next surrogate decision is asked for now,
            # even too late to avoid a wait; anyone else only if the reply can arrive in time
            must = ((self.L[cand] + e > self._limit(cand, e)) | (self.V[cand] + e > self.vcap)) & self.ledger
            self.must_n += int(must.sum())
            if self.risk and self.cal_adapt:
                self._size_calibration(cand, xhat, must)
            sal_p = np.ones(len(cand)) if self.flat else self.salience(t)[cand]
            if self.value == "confidence":
                # post hoc (round 9): the optional requests ranked as cascade ranks them, least confident first; the
                # ledger still decides the mandatory ones
                val = np.where(in_time, 1.0 - self.sur(xhat).max(1), -1.0)
            elif self.risk and self.value == "expected":
                # post hoc: the predicted drift, not the charge (prediction + the agent's margin)
                ex = np.array([self.drift.exact.get(int(x), self.drift.pred[x]) for x in xhat])
                val = np.where(in_time, sal_p * ex, -1.0)
            else:
                val = np.where(in_time, sal_p * e, -1.0)
            if self.max_wait is None:
                mo = list(np.flatnonzero(must))
            else:
                # bounded wait: a mandatory reply is only worth asking for if it can come before the
                # wait runs out, so the overdraft is held to that horizon, most valuable first --
                # else every agent past its cap is mandatory at once and the queue floods
                mv = sal_p * e
                mo = [j for j in np.argsort(-mv, kind="stable") if must[j]]
            order = mo + [j for j in np.argsort(-val) if not must[j] and val[j] >= 0]
            if self.rev_aware:
                # an answer also revises the decisions already made at its context: an upcoming request carries their
                # value (once per context), and a context with only those is asked for itself (cand index -1 - k)
                rv = (self._revisable_conf(t) if self.value == "confidence"
                      else self._revisable_value(t, np.ones(self.n) if self.flat else self.salience(t)))
                for j in mo:
                    rv.pop(int(xhat[j]), None)
                for j in order[len(mo):]:
                    val[j] += rv.pop(int(xhat[j]), 0.0)
                rc = sorted(rv, key=lambda c: -rv[c])
                opt = sorted([(val[j], j) for j in order[len(mo):]] + [(rv[c], -1 - k) for k, c in enumerate(rc)],
                             key=lambda x: -x[0])
                order = mo + [j for _, j in opt]
            for j in order:
                if j < 0:
                    if self.tokens < 1:
                        break
                    self.server.submit(-1, rc[-1 - j], t)
                    self.rehearsing.add(rc[-1 - j])
                    self.tokens -= 1
                    continue
                if not must[j] and self.tokens < 1:
                    break
                if must[j] and self.max_wait is not None and self.tokens < 1 - self.rate * (self.max_wait + 1):
                    continue
                if must[j] and self.strict and self.tokens < 1:
                    continue
                if must[j] and self.tokens < 1:
                    self.stats["overrun"] += 1
                self.server.submit(cand[j], xhat[j], t)
                if must[j]:
                    self.must_req.add(int(cand[j]))
                self.req_gen[int(cand[j])] = int(self.st.gen[cand[j]])
                self.req_dec[int(cand[j])] = int(self.ndec[cand[j]])
                self.inflight[cand[j]] = True
                self.tokens -= 1
        elif self.policy == "view_lod":
            # LOD by visibility, the MassLOD idea: everyone the viewer can see first, soonest
            # decision first, then the leftover budget to everyone else -- no ledger
            sal = self.salience(t)[cand]
            near = np.flatnonzero((sal == 1.0) & in_time)
            far = np.flatnonzero((sal < 1.0) & in_time)
            for j in np.concatenate([near[np.argsort(when[near])], far[np.argsort(when[far])]]):
                if self.tokens < 1:
                    break
                self.server.submit(cand[j], xhat[j], t)
                self.req_gen[int(cand[j])] = int(self.st.gen[cand[j]])
                self.req_dec[int(cand[j])] = int(self.ndec[cand[j]])
                self.inflight[cand[j]] = True
                self.tokens -= 1
        elif self.policy == "cascade":
            conf = -kl(self.sur(xhat), self.P[xhat]) if self.oracle else self.sur(xhat).max(1)
            order = np.argsort(conf, kind="stable")
            if self.rev_aware:
                # post hoc baseline: cascade's score (1 - confidence) per decision, summed over the decisions an answer
                # would serve or revise at its context, as PARITY prices calls by the charges they remove
                rv = self._revisable_conf(t)
                val = 1.0 - conf
                for j in order:
                    if in_time[j] or self.max_wait is not None:
                        val[j] += rv.pop(int(xhat[j]), 0.0)
                rc = sorted(rv, key=lambda c: -rv[c])
                order = [j for _, j in sorted([(val[j], j) for j in order] + [(rv[c], -1 - k) for k, c in enumerate(rc)],
                                              key=lambda x: -x[0])]
            for j in order:
                if j < 0:
                    if self.tokens < 1:
                        break
                    self.server.submit(-1, rc[-1 - j], t)
                    self.rehearsing.add(rc[-1 - j])
                    self.tokens -= 1
                    continue
                if self.tokens < 1:
                    break
                if not in_time[j] and self.max_wait is None:
                    continue                   # with a hold (post hoc baseline), a late reply is waited for
                self._request(cand[j], xhat[j], t, 0)
                self.tokens -= 1
        elif self.policy == "round_robin":
            order = np.argsort((cand - self.rr) % self.n)
            for j in order[in_time[order]]:
                if self.tokens < 1:
                    break
                self.server.submit(cand[j], xhat[j], t)
                self.req_gen[int(cand[j])] = int(self.st.gen[cand[j]])
                self.req_dec[int(cand[j])] = int(self.ndec[cand[j]])
                self.inflight[cand[j]] = True
                self.tokens -= 1
                self.rr = (cand[j] + 1) % self.n

    def _rehearse(self, t):
        """Ask the model about an unseen context next to the crowd's. A context nobody has asked
        about is charged E_MAX, so the first decision there spends most of a ledger and the second
        waits for the model -- when a situation changes for everyone at once (an alarm), the whole
        crowd waits. The neighbours of the occupied contexts (one factor changed) are where the
        crowd goes next, so their replies are bought ahead from a share of the budget: each makes
        the drift there exact and trains the surrogate there. Neighbours are ranked by how many
        people are one factor away from them; the scheduler never learns which change is coming."""
        self.rtokens = min(self.rtokens + self.rh_now * self.rate, 3 * self.rehearse * self.rate + 1)
        if self.rtokens < 1:
            return
        st, scn = self.st, self.scn
        here = np.flatnonzero(st.inside) if hasattr(st, "inside") else np.arange(self.n)
        if here.size == 0:
            return
        occ, cnt = np.unique(st.context(t, here), return_counts=True)
        if self.rehearse_orders:
            # order-free reference: a busy context seen under only some option orders is charged a
            # loose certificate (~ln 6 after one order); asking it under a missing order tightens it
            # for everyone there. Up to half the rehearsal tokens go to the largest people x charge.
            gaps = [(w * self.drift.exact.get(c, E_MAX), c) for c, w in zip(occ.tolist(), cnt.tolist())
                    if c in self.drift.rot_seen and len(self.drift.rot_seen[c]) < N_ACT
                    and c not in self.rehearsing]
            for _, c in sorted(gaps, reverse=True)[:int(self.rtokens) // 2 or (1 if self.rtokens >= 1 else 0)]:
                missing = [r for r in range(N_ACT) if r not in self.drift.rot_seen[c]]
                self.server.rot_req[c] = int(self.rng.choice(missing))
                self.server.submit(-1, c, t)
                self.rehearsing.add(c)
                self.rtokens -= 1
                self.stats["rehearsals"] += 1
            if self.rtokens < 1:
                return
        for c in self._ahead(t, here, occ, cnt)[:int(self.rtokens)]:
            self.server.submit(-1, c, t)
            self.rehearsing.add(c)
            self.rtokens -= 1
            self.stats["rehearsals"] += 1

    def _neighbours(self, occ, cnt, scores=False):
        """Unseen contexts one factor from the occupied ones occ (cnt people each), or occupied
        themselves, with no reply on the way: most people one factor away first."""
        scn = self.scn
        parts = np.stack(scn.ctx_parts(occ), 1)
        score = {}
        for f, size in enumerate(scn.SIZES):
            for v in range(size):
                nb = parts.copy()
                nb[:, f] = v
                for c, w in zip(scn.ctx_index(*nb.T).tolist(), cnt.tolist()):
                    if c not in self.drift.p and c not in self.rehearsing:
                        score[c] = score.get(c, 0) + w
        return score if scores else sorted(score, key=lambda c: (-score[c], c))

    def _ahead(self, t, here, occ, cnt):
        """The contexts to ask about ahead: with prefetch, first the unseen contexts the people here will be in
        at each horizon if they stay put (most people first), then the neighbours of the occupied ones. With
        ahead_value (PARITY), each is ranked by people x its predicted drift instead."""
        score = {}
        for h in self.prefetch:
            f, k = np.unique(self.st.context(t, here, at_step=np.full(here.size, t + h)), return_counts=True)
            for c, w in zip(f.tolist(), k.tolist()):
                if c not in self.drift.p and c not in self.rehearsing:
                    score[c] = score.get(c, 0) + w
        nbs = self._neighbours(occ, cnt, scores=True)
        v = (lambda c: min(float(self.drift.pred[c]), E_MAX)) if self.ahead_value else (lambda c: 1.0)
        first = sorted(score, key=lambda c: (-score[c] * v(c), c))
        return first + sorted((c for c in nbs if c not in score), key=lambda c: (-nbs[c] * v(c), c))

    def _fill(self, t):
        """Spend the main budget's whole tokens left after scheduling (one kept for the next second)
        on replies next to the crowd's contexts, as rehearsal does: no policy leaves the model idle."""
        k = int(self.tokens) - 1
        if k < 1:
            return
        st = self.st
        here = np.flatnonzero(st.inside) if hasattr(st, "inside") else np.arange(self.n)
        if here.size == 0:
            return
        occ, cnt = np.unique(st.context(t, here), return_counts=True)
        first = []
        if self.rev_aware:
            if self.policy == "cascade" or self.value == "confidence":
                rv = self._revisable_conf(t)
            else:
                rv = self._revisable_value(t, np.ones(self.n) if self.flat else self.salience(t))
            first = sorted(rv, key=lambda c: -rv[c])
        skip = set(first)
        for c in (first + [c for c in self._ahead(t, here, occ, cnt) if c not in skip])[:k]:
            self.server.submit(-1, c, t)
            self.rehearsing.add(c)
            self.tokens -= 1
            self.stats["fills"] += 1

    def _probe(self, t):
        """Probes from the budget left after this step's decisions, while they might pay."""
        while self.probe_q and self.tokens >= self.cost15 and self._worth_probing():
            self.server.submit(-1, self.probe_q.popleft(), t, model=1)
            self.tokens -= self.cost15
            self.stats["probes"] += 1

    def _worth_probing(self, first=30, share=0.10):
        """Probe while the small model might pay: always for the first probes, then only while it
        beat the surrogate at a useful share of the contexts it was probed at."""
        known = self.drift.exact15
        if len(known) < first:
            return True
        better = sum(1 for c, e in known.items() if e < self.drift.exact.get(c, E_MAX))
        return better >= share * len(known)

    def _request(self, i, x, t, model):
        self.server.submit(i, x, t, model)
        self.req_gen[int(i)] = int(self.st.gen[i])
        self.req_dec[int(i)] = int(self.ndec[i])
        self.req_ctx[int(i)] = int(x)
        self.inflight[i] = True

    def _schedule3(self, t, cand, xhat, in_time, in15):
        """PARITY over a three-option menu per decision -- the LLM (cost 1, charge 0, resets the
        ledger), the small model (cost15, its exact drift where learned) and the surrogate (free,
        its charge) -- as a multiple-choice knapsack: every candidate's options on their upper
        hull, the upgrades taken in order of salience-weighted drift saved per unit of model time.
        A candidate whose ledger cannot take its surrogate decision gets the cheapest option that
        keeps it under the cap first, over budget if need be."""
        e_s = self.drift(xhat)
        e_m = self.drift.small_charge(xhat)
        sal = self.salience(t)[cand]
        L = self.L[cand]
        ok_s = L + e_s <= self._limit(cand, e_s)
        ok_m = (L + e_m <= self.cap) & in15
        steps = []
        for j in range(len(cand)):
            if not ok_s[j]:
                m = 1 if ok_m[j] and e_m[j] < e_s[j] and not in_time[j] else 0
                m = 1 if ok_m[j] and self.tokens < 1 else m
                cost = self.cost15 if m == 1 else 1.0
                if self.tokens < cost:
                    self.stats["overrun"] += 1
                self._request(cand[j], xhat[j], t, m)
                self.tokens -= cost
                continue
            opts = [(0.0, e_s[j], -1)]
            if ok_m[j] and e_m[j] < e_s[j]:
                opts.append((self.cost15, e_m[j], 1))
            if in_time[j]:
                opts.append((1.0, 0.0, 0))
            hull = [opts[0]]
            for o in opts[1:]:
                while len(hull) >= 2 and (hull[-1][1] - o[1]) * (hull[-1][0] - hull[-2][0]) >= (hull[-2][1] - hull[-1][1]) * (o[0] - hull[-1][0]):
                    hull.pop()
                hull.append(o)
            for k, (a, b) in enumerate(zip(hull, hull[1:])):
                steps.append((sal[j] * (a[1] - b[1]) / (b[0] - a[0]), j, k, b[0] - a[0], b[2]))
        steps.sort(key=lambda x: -x[0])
        level, choice = {}, {}
        for eff, j, k, dc, m in steps:
            if level.get(j, 0) != k or self.tokens < dc:
                continue
            self.tokens -= dc
            level[j] = k + 1
            choice[j] = m
        for j, m in choice.items():
            self._request(cand[j], xhat[j], t, m)

    def run(self, seconds):
        for t in range(seconds):
            self.step(t)
        return self

    def _person_tail(self):
        """Percentiles of the drift rate (nats per person-hour) over every person present for at least a minute,
        and the mean of the top 1%: a tail measure that does not depend on the cap."""
        cur = self.pt >= 60
        r = np.asarray(self.person_rates + (self.pd[cur] / (self.pt[cur] / 3600.0)).tolist())
        if r.size == 0:
            return dict(person_p50=float("nan"), person_p90=float("nan"), person_p99=float("nan"), person_top1=float("nan"), persons=0)
        top = np.sort(r)[-max(1, int(np.ceil(0.01 * r.size))):]
        sd = np.asarray(self.stretch_D + self.D[self.nsur > 0].tolist())
        sq = (lambda f: float(np.percentile(sd, f))) if sd.size else (lambda f: float("nan"))
        return dict(person_p50=float(np.percentile(r, 50)), person_p90=float(np.percentile(r, 90)),
                    person_p99=float(np.percentile(r, 99)), person_top1=float(top.mean()), persons=int(r.size),
                    stretch_p90=sq(90), stretch_p99=sq(99), stretch_p999=sq(99.9))

    def _crowd(self):
        """Record only: per context, the crowd's mean decision law against the model's answer, weighted by decisions:
        total variation, and KL(model || crowd), which a crowd collapsed onto the model's top answer makes large."""
        n = self.law_sum.sum(1)
        k = n > 0
        if not k.any():
            return dict(crowd_tv=float("nan"), crowd_fkl=float("nan"))
        m = np.maximum(self.law_sum[k] / n[k, None], FLOOR)
        m /= m.sum(1, keepdims=True)
        p = self.P[np.flatnonzero(k)]
        w = n[k] / n[k].sum()
        return dict(crowd_tv=float(w @ (0.5 * np.abs(m - p).sum(1))), crowd_fkl=float(w @ kl(p, m)))

    def summary(self):
        s, st = self.stats, self.st
        hours = s["agent_s"] / 3600.0
        open_ = self.nsur > 0
        stretches = s["stretches"] + int(open_.sum())
        overflowed = s["overflowed"] + int(self.over[open_].sum())
        unforced = s["overflowed_unforced"] + int((self.over[open_] & ~self.forced_in[open_]).sum())
        with_forced = s["stretches_forced"] + int(self.forced_in[open_].sum())
        dec = s["llm"] + s["sur"]
        dec += s["small"]
        dec += s["cached"]
        steady = ((s["kl"] - self.kl_at) / max((s["agent_s"] - self.agent_s_at) / 3600.0, 1e-9)
                  if self.kl_at is not None else float("nan"))
        return dict(policy=self.policy, n=self.n, llm_frac=s["llm"] / max(dec, 1), small_frac=s["small"] / max(dec, 1), cached_frac=s["cached"] / max(dec, 1),
                    model_util=self.server.busy_s / max(len(self.dmax_t), 1), probes=s["probes"],
                    calls_per_s=self.server.calls / max(len(self.dmax_t), 1), kl_per_agent_h=s["kl"] / max(hours, 1e-9),
                    kl_steady_per_agent_h=steady,
                    kl_view_per_agent_h=s["kl_view"] / max(s["view_s"] / 3600.0, 1e-9),
                    dmax=s["dmax"], over_cap_frac=s["over_cap"] / max(s["agent_s"], 1), over_ref_frac=s["over_ref"] / max(s["agent_s"], 1),
                    stall_per_agent_h=s["stall"] / max(hours, 1e-9), stale=s["stale"], late=self.late,
                    est=s["est"], est_miss_frac=s["est_miss"] / max(s["est"], 1), est_level=s["est_level"] / max(s["est"], 1),
                    look=s["look"], look_level=s["look_level"] / max(s["look"], 1), look_miss_frac=s["look_miss"] / max(s["look"], 1),
                    overrun=s["overrun"], coverage=s["covered"] / max(s["sur"], 1),
                    stretches=stretches, overflow_frac=overflowed / max(stretches, 1),
                    overflow_unforced_frac=unforced / max(stretches, 1), forced_stretch_frac=with_forced / max(stretches, 1),
                    overflow_if_unforced=unforced / max(stretches - with_forced, 1),
                    **self._person_tail(), **self._crowd(),
                    forced_per_agent_h=s["forced"] / max(hours, 1e-9),
                    revised_per_agent_h=s["revised"] / max(hours, 1e-9), switched_per_agent_h=s["switched"] / max(hours, 1e-9),
                    rev_delay_s_per_agent_h=s["rev_delay"] / max(hours, 1e-9), kl_revised_per_agent_h=s["kl_revised"] / max(hours, 1e-9),
                    **({} if not isinstance(self.sur, Tempered) else
                       dict(serve_T=self.sur.T, serve_sel=float(np.mean(self.sur.sel)) if self.sur.sel is not None else 1.0)),
                    **st.outcomes())
