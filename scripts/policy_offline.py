"""Offline comparison of migration policies for Paper C (RQ3).

Uses the same VMs, carbon data, migration model and first proposals as
payback_offline.py (imported from it) and asks which of the proposed moves
each policy would make:

  none    P0, never migrate
  all     migrate every proposal at once (the RQ2 "migrate all" column)
  p2      P2, migrate when the saving expected within a fixed horizon H
          covers the migration cost (H = 6, 24, 168 h; margin 0)
  p3      P3, migrate when the estimated probability that the VM outlives
          its payback time, S(a + T*) / S(a), is at least q (q = 0.5, 0.75, 0.9)
  p3 EV   P3 with an expected-value gate (added 6 Dec 2026 after the training
          results): migrate when P_vm * PUE * integral, from t + D to the end of
          the end of the split's accounting window (day 14 for train, the trace
          end for eval), of S(age) / S(a) * (I_s - I_d) exceeds the migration
          cost. The survival curve inside the integral is taken in hourly steps.
  p3 EV and q   both gates at once: the expected-value gate decides whether the
          stake is worth it, the probability gate decides when to move.
  oracle  P4, migrate exactly the proposals with a positive net saving

Checks. "once" takes each policy's decision at the first proposal only, as
fixed before any policy result was seen. "recheck" was added on 5 Dec 2026
after the training-split results (see the design note): P2 and P3 check again
at VM ages of 1, 2, 4 ... 256 h and migrate at the first check that passes,
to the region cleanest at that hour; a check is skipped when no region is
cleaner than home. Waiting can change the outcome, so the first-proposal
oracle is not a strict upper bound for re-checking policies; the "recheck"
oracle takes each VM's best check with hindsight (or no move).

S is one pooled Kaplan-Meier curve of VM lifetime, fitted on training-split
VMs created after the trace start (deletions after day 14 are censored). The
same curve is used for the eval split, so eval VMs never inform it. Beyond
the last observed lifetime the curve is held at its last value; the share of
P3 checks that need it there is reported.

VMs already running at the trace start have unknown age. They are left out
of the curve fit, their age at a check is taken as the time since the trace
start (a lower bound), and results are reported for all VMs and for the
groups age:known and age:unknown.

P2 and P3 need the payback time T* when a check is made. Two versions:
  perfect      T* from the actual future carbon intensity
  persistence  T* from the current gap I_s(h) - I_d(h) held constant
Outcomes are always scored on the actual carbon intensity. Savings of VMs
censored at the end of the split are counted up to that point, as in RQ2.

Usage (same data arguments as payback_offline.py):
    python scripts\\policy_offline.py --vmtable data\\AzureVMTraces\\vmtable_with_header.csv --has-header
        --carboncast-dir data\\carboncast --ci-start 2021-01-04T00:00 [--split train]
        [--regions PJM,CISO,ERCO,BPAT] [--out results\\paper-c\\policy-train-main]
"""

import argparse
import os

import numpy as np
import pandas as pd

from payback_offline import (BANDWIDTH_GBPS, CLASSES, E_NET_KWH_PER_GB, POWER_BASES, SPLIT_S, build_pairs, fail,
                             first_proposals, load_ci, load_huawei, load_vms, migration, vm_kw)

P2_HORIZONS_H = (6, 24, 168)
P3_THRESHOLDS = (0.5, 0.75, 0.9)
GAP_ESTIMATES = ("persistence", "trailing24")
CI_KNOWLEDGE = ("perfect",) + GAP_ESTIMATES
TRAILING_H = 24
RECHECK_AGES_H = (1, 2, 4, 8, 16, 32, 64, 128, 256)
SURVIVAL_REPORT_H = (1, 6, 24, 72, 168, 336)
NO, YES, UNDETERMINED = 0, 1, 2


# ---------------------------------------------------------------- survival

class KaplanMeier:
    """Right-censored Kaplan-Meier estimate of lifetime in hours."""

    def __init__(self, dur_h, event):
        dur_h = np.asarray(dur_h, dtype=float)
        event = np.asarray(event, dtype=bool)
        if len(dur_h) == 0:
            fail("no VMs to fit the survival curve")
        if (dur_h < 0).any():
            fail("negative lifetime in the survival fit")
        srt = np.sort(dur_h)
        times, deaths = np.unique(dur_h[event], return_counts=True)
        at_risk = len(srt) - np.searchsorted(srt, times, side="left")
        self.times = times
        self.surv = np.cumprod(1.0 - deaths / at_risk)
        self.n = len(dur_h)
        self.events = int(event.sum())
        self.last_h = float(srt[-1])

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        i = np.searchsorted(self.times, x, side="right")
        out = np.ones_like(x)
        pos = i > 0
        out[pos] = self.surv[i[pos] - 1]
        return out


def fit_survival(train_vms):
    born = train_vms[train_vms["created"] > 0]
    dur = born["end_h"].to_numpy() - born["start_h"].to_numpy()
    return KaplanMeier(dur, ~born["censored"].to_numpy())


# ---------------------------------------------------------------- payback search

class FastPair:
    """Same first-crossing search as Pair in payback_offline.py, done in one sorted lookup.

    Row j0 of the table holds the running maximum of G from hour j0 + 1 to the end
    of the window, padded with its last value. Each row is shifted by j0 * B, with B
    larger than the range of G, so the whole table is one sorted array.
    """

    def __init__(self, pr):
        self.pr = pr
        self.g, self.G, self.H = pr.g, pr.G, pr.H
        H = self.H
        table = np.empty((H, H))
        for j0 in range(H):
            cm = np.maximum.accumulate(self.G[j0 + 1:])
            table[j0, :len(cm)] = cm
            table[j0, len(cm):] = cm[-1]
        self.row_max = table[:, -1].copy()
        self.B = float(self.G.max() - self.G.min() + 1.0)
        self.flat = (table + (np.arange(H) * self.B)[:, None]).ravel()

    def at(self, x):
        return self.pr.at(x)

    def set_survival(self, s_hour, acct_end_h):
        g = np.where(np.arange(self.H) < acct_end_h, self.g, 0.0)
        self.ev = survival_weight_table(g, s_hour, self.H)

    def ev_weight(self, a, s0, s_hour):
        """Survival-weighted gap integral from a to the end of the window (see survival_weight_table)."""
        ja = np.floor(a).astype(int)
        return self.g[ja] * s_hour[ja - s0] * (ja + 1 - a) + self.ev[s0, ja + 1]

    def first_crossing(self, a, rise):
        """First time x >= a at which G(x) - G(a) >= rise (rise > 0). inf if never in the window."""
        out = np.full(len(a), np.inf)
        ok = (a < self.H) & np.isfinite(rise)
        if not ok.any():
            return out
        ids = np.nonzero(ok)[0]
        j0 = np.floor(a[ids]).astype(int)
        ga = self.pr.at(a[ids])
        tgt = ga + rise[ids]
        found = tgt <= self.row_max[j0]
        ids, j0, ga, tgt = ids[found], j0[found], ga[found], tgt[found]
        q = np.searchsorted(self.flat, tgt + j0 * self.B, side="left")
        pos = q - j0 * self.H
        if ((pos < 0) | (pos >= self.H - j0)).any():
            fail("payback search left its row; the carbon data range is too wide for the lookup table")
        seg = j0 + pos
        start_t = np.where(pos == 0, a[ids], seg)
        start_g = np.where(pos == 0, ga, self.G[seg])
        out[ids] = start_t + (tgt - start_g) / self.g[seg]
        return out


def survival_weight_table(g, s_hour, H):
    """T[s0, j0] = sum over hours j >= j0 of g[j] * s_hour[j - s0].

    s0 is the hour in which the VM started and s_hour[i] the survival curve at an
    age of i + 0.5 h, so T gives the survival-weighted integral of g from hour j0
    to the end of the window in hourly steps. Column H is zero.
    """
    T = np.zeros((H, H + 1))
    for s0 in range(H):
        v = g[s0:H] * s_hour[:H - s0]
        T[s0, s0:H] = np.cumsum(v[::-1])[::-1]
    return T


# ---------------------------------------------------------------- checks

def check_schedule(p, v, ci):
    """Hours, destinations and validity of each VM's checks; check 0 is the first proposal."""
    H = ci.shape[1]
    n = len(p)
    home, t0 = p["home"].to_numpy(), p["t_dec"].to_numpy()
    start_h, end_h = v["start_h"].to_numpy(), v["end_h"].to_numpy()
    cleanest = ci.argmin(axis=0)
    cmin = ci.min(axis=0)
    hours = [t0]
    valid = [np.ones(n, dtype=bool)]
    for age in RECHECK_AGES_H:
        h = np.ceil(start_h + age).astype(int)
        ok = (h > t0) & (h < end_h) & (h < H)
        hc = np.where(ok, h, 0)
        ok &= ci[home, hc] > cmin[hc]
        hours.append(np.where(ok, h, t0))
        valid.append(ok)
    hours = np.vstack(hours)
    valid = np.vstack(valid)
    dest = cleanest[hours]
    if (ci[home[None, :], hours][valid] <= ci[dest, hours][valid]).any():
        fail("a check goes to a region that is not cleaner at that hour")
    return hours, valid, dest


# ---------------------------------------------------------------- scoring

def score_rows(key, label, m, base, net_once, entries):
    """One output row per policy entry for the VMs selected by mask m."""
    out = []
    oracle = np.clip(net_once[m], 0, None).sum()
    for e in entries:
        take, got_net, status = e["take"][m], e["net"][m], e["status"][m]
        n_take = int(take.sum())
        got = got_net[take].sum()
        wait = e.get("wait")
        out.append({
            **key, "group": label, "policy": e["policy"], "parameter": e["parameter"],
            "ci_knowledge": e["knowledge"], "checks": e["checks"],
            "proposals": int(m.sum()), "migrated": n_take, "share_migrated": n_take / m.sum(),
            "baseline_kg": base / 1000, "net_kg": got / 1000,
            "net_pct_of_baseline": 100 * got / base if base > 0 else np.nan,
            "first_proposal_oracle_kg": oracle / 1000,
            "share_of_first_proposal_oracle": got / oracle if oracle > 0 else np.nan,
            "migrated_not_paid_back": int((take & (status == NO)).sum()),
            "migrated_undetermined": int((take & (status == UNDETERMINED)).sum()),
            "loss_kg": got_net[take & (got_net < 0)].sum() / 1000,
            "median_wait_h": float(np.median(wait[m][take])) if wait is not None and n_take else np.nan,
            "share_beyond_survival_support": np.nan if e.get("beyond") is None else e["beyond"],
        })
    return out


def evaluate(vms, ci, pairs, seeds, pue, km, acct_end_h):
    rows = []
    H = ci.shape[1]
    K = 1 + len(RECHECK_AGES_H)
    home_prefix = np.concatenate([np.zeros((ci.shape[0], 1)), np.cumsum(ci, axis=1)], axis=1)
    s_hour = km(np.arange(H + 1) + 0.5)
    life_table = survival_weight_table((np.arange(H) < acct_end_h).astype(float), s_hour, H)
    for pr in pairs.values():
        pr.set_survival(s_hour, acct_end_h)
    for seed in seeds:
        prop = first_proposals(vms, ci, seed)
        sel = prop["alive_at_decision"].to_numpy()
        p = prop[sel].reset_index(drop=True)
        v = vms[sel].reset_index(drop=True)
        n = len(p)
        src, t0 = p["home"].to_numpy(), p["t_dec"].to_numpy()
        end_h, cens = v["end_h"].to_numpy(), v["censored"].to_numpy()
        mem = v["mem_gb"].to_numpy()
        start_h = v["start_h"].to_numpy()
        s0 = np.floor(start_h).astype(int)
        if (s0 < 0).any() or (s0 >= H).any():
            fail("a VM starts outside the carbon window")
        age_known = v["created"].to_numpy() > 0
        hours, valid, dest = check_schedule(p, v, ci)
        ages = hours - start_h[None, :]
        s_age = km(ages)
        ibar = 0.5 * (ci[src[None, :], hours] + ci[dest, hours])
        gap = ci[src[None, :], hours] - ci[dest, hours]
        span = np.minimum(hours, TRAILING_H)
        trailing = ((home_prefix[src[None, :], hours] - home_prefix[src[None, :], hours - span])
                    - (home_prefix[dest, hours] - home_prefix[dest, hours - span])) / span
        est = {"persistence": gap, "trailing24": trailing}
        groups = [("all", np.ones(n, dtype=bool))]
        if (~age_known).any():
            groups += [("age:known", age_known), ("age:unknown", ~age_known)]
        cols = np.arange(n)
        for basis in POWER_BASES:
            p_kw = vm_kw(v["avg_cpu"].to_numpy(), v["vcpu"].to_numpy(), basis)
            j_end = np.minimum(np.floor(end_h).astype(int), H - 1)
            base_int = (home_prefix[src, j_end] + (end_h - j_end) * ci[src, j_end]) - home_prefix[src, t0]
            baseline_g = p_kw * pue * base_int
            for cls, cdef in CLASSES.items():
                for bw in BANDWIDTH_GBPS:
                    v_gb, e_srv, dur = migration(mem, cdef["k"], bw)
                    for e_net in E_NET_KWH_PER_GB:
                        net = np.zeros((K, n))
                        status = np.full((K, n), NO, dtype=np.int8)
                        p3 = {kn: np.zeros((K, n)) for kn in CI_KNOWLEDGE}
                        beyond = {kn: np.zeros((K, n), dtype=bool) for kn in CI_KNOWLEDGE}
                        p2 = {(kn, h): np.zeros((K, n), dtype=bool) for kn in CI_KNOWLEDGE for h in P2_HORIZONS_H}
                        ev = {kn: np.zeros((K, n), dtype=bool) for kn in CI_KNOWLEDGE}
                        for k in range(K):
                            vk = valid[k]
                            hk, dk = hours[k], dest[k]
                            c_mig = (e_srv * pue + e_net * v_gb) * ibar[k]
                            with np.errstate(divide="ignore"):
                                rise = np.where(p_kw > 0, c_mig / (p_kw * pue), np.inf)
                            a = hk + dur
                            x = np.full(n, np.inf)
                            s_life = np.zeros(n)
                            gain = {h: np.zeros(n) for h in P2_HORIZONS_H}
                            inw = vk & (a < acct_end_h)
                            w = {kn: np.zeros(n) for kn in CI_KNOWLEDGE}
                            wi = np.nonzero(inw)[0]
                            ja = np.floor(a[wi]).astype(int)
                            life = s_hour[ja - s0[wi]] * (ja + 1 - a[wi]) + life_table[s0[wi], ja + 1]
                            for kn in GAP_ESTIMATES:
                                w[kn][wi] = est[kn][k][wi] * life
                            for (s, d), pr in pairs.items():
                                idx = np.nonzero(vk & (src == s) & (dk == d))[0]
                                if len(idx) == 0:
                                    continue
                                x[idx] = pr.first_crossing(a[idx], rise[idx])
                                li = idx[end_h[idx] > a[idx]]
                                s_life[li] = p_kw[li] * pue * (pr.at(end_h[li]) - pr.at(a[li]))
                                for h in P2_HORIZONS_H:
                                    b = np.minimum(hk[idx] + h, H).astype(float)
                                    ok = b > a[idx]
                                    oi = idx[ok]
                                    gain[h][oi] = pr.at(b[ok]) - pr.at(a[oi])
                                ei = idx[a[idx] < acct_end_h]
                                w["perfect"][ei] = pr.ev_weight(a[ei], s0[ei], s_hour)
                            net[k] = np.where(vk, s_life - c_mig, 0.0)
                            paid = x <= end_h
                            status[k] = np.where(paid, YES, np.where(cens, UNDETERMINED, NO))
                            with np.errstate(divide="ignore", invalid="ignore"):
                                tstar = {"perfect": x - hk}
                                for kn in GAP_ESTIMATES:
                                    gk = est[kn][k]
                                    tstar[kn] = np.where(gk > 0, dur + rise / gk, np.inf)
                            for kn, ts in tstar.items():
                                fin = vk & np.isfinite(ts)
                                target = np.where(fin, ages[k] + np.where(fin, ts, 0.0), np.inf)
                                ok = fin & (s_age[k] > 0)
                                prob = np.zeros(n)
                                prob[ok] = km(target[ok]) / s_age[k][ok]
                                p3[kn][k] = prob
                                beyond[kn][k] = fin & (target > km.last_h)
                            for kn in CI_KNOWLEDGE:
                                okw = inw & (s_age[k] > 0)
                                ev[kn][k][okw] = w[kn][okw] / s_age[k][okw] >= rise[okw]
                            for h in P2_HORIZONS_H:
                                p2[("perfect", h)][k] = vk & (gain[h] >= rise)
                                for kn in GAP_ESTIMATES:
                                    gk = est[kn][k]
                                    p2[(kn, h)][k] = vk & (gk > 0) & (gk * np.maximum(h - dur, 0.0) >= rise)

                        net_once, status_once = net[0], status[0]
                        none = np.zeros(n, dtype=bool)
                        entries = [
                            {"policy": "none", "parameter": "", "knowledge": "not used", "checks": "once",
                             "take": none, "net": net_once, "status": status_once},
                            {"policy": "all", "parameter": "", "knowledge": "not used", "checks": "once",
                             "take": ~none, "net": net_once, "status": status_once},
                            {"policy": "oracle", "parameter": "", "knowledge": "not used", "checks": "once",
                             "take": net_once > 0, "net": net_once, "status": status_once},
                        ]
                        masked = np.where(valid, net, -np.inf)
                        best_k = masked.argmax(axis=0)
                        best = masked[best_k, cols]
                        entries.append({"policy": "oracle", "parameter": "", "knowledge": "not used",
                                        "checks": "recheck", "take": best > 0,
                                        "net": np.where(best > 0, best, 0.0),
                                        "status": status[best_k, cols],
                                        "wait": hours[best_k, cols] - t0})

                        def add(policy, param, kn, passed, bey):
                            entries.append({"policy": policy, "parameter": param, "knowledge": kn,
                                            "checks": "once", "take": passed[0], "net": net_once,
                                            "status": status_once,
                                            "beyond": None if bey is None else float(bey[0].mean())})
                            any_pass = passed.any(axis=0)
                            first = passed.argmax(axis=0)
                            entries.append({"policy": policy, "parameter": param, "knowledge": kn,
                                            "checks": "recheck", "take": any_pass,
                                            "net": net[first, cols], "status": status[first, cols],
                                            "wait": hours[first, cols] - t0,
                                            "beyond": None if bey is None else float(bey[valid].mean())})

                        for kn in CI_KNOWLEDGE:
                            for h in P2_HORIZONS_H:
                                add("p2", f"H={h}h", kn, p2[(kn, h)], None)
                            for q in P3_THRESHOLDS:
                                add("p3", f"q={q}", kn, p3[kn] >= q, beyond[kn])
                            add("p3", "EV", kn, ev[kn], None)
                            for q in P3_THRESHOLDS:
                                add("p3", f"EV and q={q}", kn, ev[kn] & (p3[kn] >= q), beyond[kn])
                        key = {"seed": seed, "power_basis": basis, "workload_class": cls,
                               "k": round(cdef["k"], 4), "bandwidth_gbps": bw, "e_net_kwh_per_gb": e_net}
                        for label, m in groups:
                            if m.any():
                                rows += score_rows(key, label, m, baseline_g[m].sum(), net_once, entries)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Offline migration policy comparison for Paper C (RQ3).")
    ap.add_argument("--vmtable", required=True)
    ap.add_argument("--has-header", action="store_true")
    ap.add_argument("--vm-format", choices=["azure", "huawei"], default="azure")
    ap.add_argument("--assumed-cpu", type=float,
                    help="average CPU utilisation in percent for every VM; required for --vm-format huawei")
    ap.add_argument("--carboncast-dir", required=True)
    ap.add_argument("--regions", default="PJM,CISO,ERCO,BPAT")
    ap.add_argument("--ci-basis", choices=["lifecycle", "direct"], default="lifecycle")
    ap.add_argument("--ci-start", required=True, help="UTC hour mapped to trace second 0, e.g. 2021-01-04T00:00")
    ap.add_argument("--split", choices=["train", "eval"], default="train",
                    help="the survival curve is always fitted on train")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--pue", type=float, default=1.0)
    ap.add_argument("--out", default=os.path.join("results", "paper-c"))
    args = ap.parse_args()

    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    if len(regions) < 2:
        fail("need at least two regions")
    seeds = [int(s) for s in args.seeds.split(",")]
    start = pd.Timestamp(args.ci_start)
    if start != start.floor("h"):
        fail("--ci-start must be on the hour")
    if args.pue < 1.0:
        fail("--pue must be at least 1.0")

    if args.vm_format == "huawei":
        if args.assumed_cpu is None or not 0 <= args.assumed_cpu <= 100:
            fail("--vm-format huawei needs --assumed-cpu between 0 and 100")
        if args.has_header:
            fail("--has-header applies to the Azure table only; the Huawei file always has one")
        def load(sp):
            return load_huawei(args.vmtable, sp, args.assumed_cpu)
        workload = f"huawei-cpu{args.assumed_cpu:g}"
    else:
        if args.assumed_cpu is not None:
            fail("--assumed-cpu applies to the Huawei trace only; Azure records CPU utilisation")
        def load(sp):
            return load_vms(args.vmtable, args.has_header, sp)
        workload = "azure"

    train_vms, trace_end_s = load("train")
    km = fit_survival(train_vms)
    vms = train_vms if args.split == "train" else load(args.split)[0]
    del train_vms

    trace_hours = int(np.ceil(trace_end_s / 3600.0))
    ci = load_ci(args.carboncast_dir, regions, args.ci_basis, start, trace_hours)
    pairs = {key: FastPair(pr) for key, pr in build_pairs(ci).items()}
    os.makedirs(args.out, exist_ok=True)
    label = f"{workload}-{'-'.join(r.lower() for r in regions)}-{args.ci_basis}-{start:%Y%m%d}-{args.split}"

    unknown = int((vms["created"] <= 0).sum())
    print(f"Regions: {regions}; carbon basis: {args.ci_basis}; window from {start} UTC; split: {args.split}")
    print(f"Workload: {workload}; VMs in split: {len(vms):,}; age unknown (running at trace start): {unknown:,}")
    print(f"Survival curve: {km.n:,} training VMs created after the trace start, {km.events:,} deletions, "
          f"last observed lifetime {km.last_h:.1f} h")
    print("S(t) at " + ", ".join(f"{h} h {float(km(h)):.3f}" for h in SURVIVAL_REPORT_H))

    acct_end_h = min(trace_hours, SPLIT_S / 3600.0) if args.split == "train" else float(trace_hours)
    print(f"P3 EV counts expected savings up to hour {acct_end_h:g}, where this split's accounting ends")
    res = evaluate(vms, ci, pairs, seeds, args.pue, km, acct_end_h)
    f1 = os.path.join(args.out, f"rq3-policies-{label}.csv")
    res.to_csv(f1, index=False)
    surv = pd.DataFrame({"lifetime_h": km.times, "survival": km.surv})
    f2 = os.path.join(args.out, f"rq3-survival-{label}.csv")
    surv.to_csv(f2, index=False)

    head = res[(res["group"] == "all") & (res["power_basis"] == "attributed") & (res["bandwidth_gbps"] == 1.0)
               & (res["ci_knowledge"].isin(["not used", "persistence"])) & (res["policy"] != "none")]
    head = head.groupby(["workload_class", "e_net_kwh_per_gb", "policy", "parameter", "checks"]).agg(
        migrated=("share_migrated", "mean"), net_pct=("net_pct_of_baseline", "mean"),
        of_oracle=("share_of_first_proposal_oracle", "mean")).reset_index()
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print("\nRQ3, all VMs, attributed basis, 1 Gbps, persistence foresight, mean over seeds:")
        print(head[head["workload_class"].isin(["idle", "specweb"])].round(3).to_string(index=False))
    print(f"\nWrote {f1}\nWrote {f2}")


if __name__ == "__main__":
    main()
