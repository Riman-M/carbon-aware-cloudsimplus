"""Capacity-limited migration planner for Paper C (simulator stage).

Runs the frozen policies on a VM sample, hour by hour, with a finite number of
free slots in each region. It uses the same VM-level carbon accounting and the
same policy code as policy_offline.py, so with unlimited headroom it must
reproduce policy_offline.py on the same sample; --validate checks that and
fails if it does not.

Policies (frozen on 7 Dec 2026, tag paper-c-policies-frozen):
  all     migrate every proposal at its first check
  p2      H = 24 h, re-checks, 24-hour trailing gap
  p3      EV and q = 0.5, re-checks, 24-hour trailing gap
  oracle  hindsight-greedy: aims at each VM's best check; if that check finds
          no room, takes the next later check with a positive net saving.
          Not an upper bound once capacity binds.

Capacity model (design note, 8 Dec 2026):
  - Each region reserves its own peak home demand (cores and memory, from the
    sample with every VM at home), so arrivals always fit. Only the headroom
    s times that peak is open to migrants.
  - Room is checked against the migrants present at that hour only. A
    migrant's space is released at the first hour boundary after it ends.
  - At a check the VM goes to the cleanest region cleaner than home that has
    room, and the policy's gate is evaluated for that destination. With room
    everywhere this is the offline rule.
  - Within an hour, all, p2 and p3 are served in order of the EV estimate for
    the cleanest destination (largest first); the oracle by realized saving.

Usage:
    python scripts\\capacity_planner.py --vmtable data\\AzureVMTraces\\vmtable_with_header.csv --has-header
        --carboncast-dir data\\carboncast --ci-start 2021-01-04T00:00 --split train
        --sample-size 20000 [--headroom 0.25,0.5,1.0,inf] [--validate]
"""

import argparse
import math
import os
import random
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from payback_offline import (CLASSES, E_NET_KWH_PER_GB, POWER_BASES, SPLIT_S, build_pairs, fail,
                             first_proposals, load_ci, load_huawei, load_vms, migration, vm_kw)
from policy_offline import (FastPair, RECHECK_AGES_H, TRAILING_H, check_schedule, evaluate, fit_survival,
                            survival_weight_table)

BANDWIDTH_GBPS = 1.0
P2_H = 24
P3_Q = 0.5
POLICIES = ("all", "p2", "p3", "oracle")
OFFLINE_NAMES = {
    "all": ("all", "", "once", "not used"),
    "p2": ("p2", "H=24h", "recheck", "trailing24"),
    "p3": ("p3", "EV and q=0.5", "recheck", "trailing24"),
    "oracle": ("oracle", "", "recheck", "not used"),
}


# ---------------------------------------------------------------- sample

def sample_vms(vms, size, seed):
    """Algorithm R over the VMs in creation order, as in the fixed sampler (commit 1f3e7ae)."""
    if size >= len(vms):
        fail(f"sample size {size} is not smaller than the {len(vms)} VMs in the split")
    order = np.argsort(vms["created"].to_numpy(), kind="stable")
    rng = random.Random(seed)
    kept = list(order[:size])
    for seen, idx in enumerate(order[size:], start=size + 1):
        j = rng.randrange(seen)
        if j < size:
            kept[j] = idx
    kept = np.sort(np.array(kept))
    out = vms.iloc[order[np.isin(order, kept)]].reset_index(drop=True)
    if len(out) != size:
        fail("sampler returned the wrong number of VMs")
    return out


# ---------------------------------------------------------------- checks and candidates

def candidates(ci, home, hours, valid):
    """Destinations for each check: the regions cleaner than home at that hour, cleanest first."""
    order = np.argsort(ci, axis=0, kind="stable")              # regions sorted by intensity, per hour
    K, n = hours.shape
    R = ci.shape[0] - 1
    dest = np.full((K, R, n), -1, dtype=int)
    for k in range(K):
        pos = order[:, hours[k]]                                 # (regions, n)
        cleaner = ci[pos, hours[k][None, :]] < ci[home, hours[k]][None, :]
        for r in range(R):
            ok = valid[k] & cleaner[r]
            dest[k, r] = np.where(ok, pos[r], -1)
    return dest


def home_peaks(v, home, n_reg, H):
    """Peak cores and memory per region with every VM at home, hourly occupancy."""
    cores = np.zeros((n_reg, H + 1))
    mem = np.zeros((n_reg, H + 1))
    s = np.floor(v["start_h"].to_numpy()).astype(int)
    e = np.minimum(np.ceil(v["end_h"].to_numpy()).astype(int), H)
    np.add.at(cores, (home, s), v["vcpu"].to_numpy())
    np.add.at(cores, (home, e), -v["vcpu"].to_numpy())
    np.add.at(mem, (home, s), v["mem_gb"].to_numpy())
    np.add.at(mem, (home, e), -v["mem_gb"].to_numpy())
    return np.cumsum(cores, axis=1).max(axis=1), np.cumsum(mem, axis=1).max(axis=1)


def pair_tables(pairs, n_reg, H):
    """Running integral G and hourly gap g of every ordered pair, taken from the same Pair objects."""
    Gm = np.zeros((n_reg, n_reg, H + 1))
    gm = np.zeros((n_reg, n_reg, H))
    for (s, d), pr in pairs.items():
        Gm[s, d], gm[s, d] = pr.G, pr.g
    return Gm, gm


def G_at(Gm, gm, s, d, x):
    """Pair.at for many (s, d, x) at once."""
    j = np.minimum(np.floor(x).astype(int), Gm.shape[2] - 2)
    return Gm[s, d, j] + (x - j) * gm[s, d, j]


# ---------------------------------------------------------------- allocation

def allocate(gate, prio, net, dest, hours, end_h, cores, mem, cap_c, cap_m):
    """Serve checks hour by hour against the migrant headroom of each region."""
    K, R, n = gate.shape
    possible = gate.any(axis=1)                                   # (K, n)
    kk, vv = np.nonzero(possible)
    if len(kk) == 0:
        return np.zeros(n, bool), np.zeros(n), np.full(n, -1), np.full(n, -1), 0
    hrs = hours[kk, vv]
    pr = prio[kk, vv] if prio.ndim == 2 else prio[kk, 0, vv]
    ev_order = np.lexsort((vv, -pr, hrs))
    kk, vv, hrs = kk[ev_order], vv[ev_order], hrs[ev_order]
    used_c = [0.0] * len(cap_c)
    used_m = [0.0] * len(cap_m)
    cap_c, cap_m = list(cap_c), list(cap_m)
    release = defaultdict(list)
    done = np.zeros(n, bool)
    got = np.zeros(n)
    at_k = np.full(n, -1)
    at_r = np.full(n, -1)
    no_room = 0
    rel_hour = np.ceil(end_h).astype(int)
    cl, ml = cores.tolist(), mem.tolist()
    current = -1
    for k, v, h in zip(kk.tolist(), vv.tolist(), hrs.tolist()):
        if h != current:
            for hh in [x for x in release if x <= h]:
                for d, c, m in release.pop(hh):
                    used_c[d] -= c
                    used_m[d] -= m
            current = h
        if done[v]:
            continue
        chosen = -1
        for r in range(R):
            d = dest[k, r, v]
            if d < 0:
                break
            if used_c[d] + cl[v] <= cap_c[d] and used_m[d] + ml[v] <= cap_m[d]:
                chosen = r
                break
        if chosen < 0:
            no_room += 1
            continue
        if not gate[k, chosen, v]:
            continue
        d = dest[k, chosen, v]
        used_c[d] += cl[v]
        used_m[d] += ml[v]
        release[int(rel_hour[v])].append((d, cl[v], ml[v]))
        done[v] = True
        got[v] = net[k, chosen, v]
        at_k[v], at_r[v] = k, chosen
    return done, got, at_k, at_r, no_room


# ---------------------------------------------------------------- one seed

def run_seed(vms, ci, pairs, seed, pue, km, acct_end_h, headrooms, on_alloc=None):
    """All cells for one seed. on_alloc, if given, receives each cell's decisions (used by make_segments.py)."""
    n_reg, H = ci.shape
    prop = first_proposals(vms, ci, seed)
    sel = prop["alive_at_decision"].to_numpy()
    p = prop[sel].reset_index(drop=True)
    v = vms[sel].reset_index(drop=True)
    n = len(p)
    home_all = prop["home"].to_numpy()
    peak_c, peak_m = home_peaks(vms, home_all, n_reg, H)

    src, t0 = p["home"].to_numpy(), p["t_dec"].to_numpy()
    end_h = v["end_h"].to_numpy()
    start_h = v["start_h"].to_numpy()
    s0 = np.floor(start_h).astype(int)
    mem, cores = v["mem_gb"].to_numpy(dtype=float), v["vcpu"].to_numpy(dtype=float)
    hours, valid, _ = check_schedule(p, v, ci)
    K = hours.shape[0]
    R = n_reg - 1
    dest = candidates(ci, src, hours, valid)
    has = dest >= 0
    dsafe = np.where(has, dest, 0)
    ages = hours - start_h[None, :]
    s_age = km(ages)
    s_hour = km(np.arange(H + 1) + 0.5)
    life_table = survival_weight_table((np.arange(H) < acct_end_h).astype(float), s_hour, H)
    prefix = np.concatenate([np.zeros((n_reg, 1)), np.cumsum(ci, axis=1)], axis=1)
    span = np.minimum(hours, TRAILING_H)
    ci_src = ci[src[None, :], hours]                                     # (K, n)
    ci_dst = ci[dsafe, hours[:, None, :]]                                # (K, R, n)
    ibar = 0.5 * (ci_src[:, None, :] + ci_dst)
    tr_src = (prefix[src[None, :], hours] - prefix[src[None, :], hours - span]) / span
    tr_dst = (prefix[dsafe, hours[:, None, :]] - prefix[dsafe, (hours - span)[:, None, :]]) / span[:, None, :]
    trailing = tr_src[:, None, :] - tr_dst                               # (K, R, n)

    Gm, gm = pair_tables(pairs, n_reg, H)
    src3 = np.broadcast_to(src[None, None, :], (K, R, n))
    end3 = np.broadcast_to(end_h[None, None, :], (K, R, n))
    j_end = np.minimum(np.floor(end_h).astype(int), H - 1)
    base_int = (prefix[src, j_end] + (end_h - j_end) * ci[src, j_end]) - prefix[src, t0]
    rows = []
    for basis in POWER_BASES:
        p_kw = vm_kw(v["avg_cpu"].to_numpy(), v["vcpu"].to_numpy(), basis)
        baseline = p_kw * pue * base_int
        for cls, cdef in CLASSES.items():
            v_gb, e_srv, dur = migration(mem, cdef["k"], BANDWIDTH_GBPS)
            a = hours + dur[None, :]                                     # (K, n)
            inw = valid & (a < acct_end_h)
            ja = np.floor(np.where(inw, a, 0)).astype(int)
            life = np.zeros((K, n))
            life[inw] = (s_hour[(ja - s0[None, :])[inw]] * (ja + 1 - a)[inw]
                         + life_table[np.broadcast_to(s0, (K, n))[inw], (ja + 1)[inw]])
            a3 = np.broadcast_to(a[:, None, :], (K, R, n))
            for e_net in E_NET_KWH_PER_GB:
                c_mig = (e_srv * pue + e_net * v_gb)[None, None, :] * ibar      # (K, R, n)
                with np.errstate(divide="ignore", invalid="ignore"):
                    rise = np.where(p_kw[None, None, :] > 0, c_mig / (p_kw * pue)[None, None, :], np.inf)
                live = has & (end_h[None, None, :] > a[:, None, :])
                gain = np.zeros((K, R, n))
                gain[live] = (G_at(Gm, gm, src3[live], dsafe[live], end3[live])
                              - G_at(Gm, gm, src3[live], dsafe[live], a3[live]))
                net = np.where(has, (p_kw * pue)[None, None, :] * gain - c_mig, 0.0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    tstar = np.where(trailing > 0, dur[None, None, :] + rise / trailing, np.inf)
                    fin = has & np.isfinite(tstar)
                    target = np.where(fin, ages[:, None, :] + np.where(fin, tstar, 0.0), np.inf)
                    prob = np.zeros((K, R, n))
                    okp = fin & (s_age[:, None, :] > 0)
                    prob[okp] = km(target[okp]) / np.broadcast_to(s_age[:, None, :], (K, R, n))[okp]
                    w = trailing * life[:, None, :]
                    okw = has & inw[:, None, :] & (s_age[:, None, :] > 0)
                    ev_ok = np.zeros((K, R, n), bool)
                    ev_ok[okw] = w[okw] / np.broadcast_to(s_age[:, None, :], (K, R, n))[okw] >= rise[okw]
                    ev_est = np.where(okw, (p_kw * pue)[None, None, :] * w
                                      / np.where(s_age[:, None, :] > 0, s_age[:, None, :], 1.0) - c_mig, -np.inf)
                p3_gate = has & ev_ok & (prob >= P3_Q)
                p2_gate = has & (trailing > 0) & (trailing * np.maximum(P2_H - dur, 0.0)[None, None, :] >= rise)
                all_gate = np.zeros((K, R, n), bool)
                all_gate[0] = has[0]
                masked = np.where(has[:, 0, :], net[:, 0, :], -np.inf)
                kbest = masked.argmax(axis=0)
                later = np.arange(K)[:, None] >= kbest[None, :]
                oracle_gate = has & (net > 0) & later[:, None, :]
                gates = {"all": all_gate, "p2": p2_gate, "p3": p3_gate, "oracle": oracle_gate}
                prios = {"all": ev_est[:, 0, :], "p2": ev_est[:, 0, :], "p3": ev_est[:, 0, :], "oracle": net}
                for s in headrooms:
                    cap_c = peak_c * s if np.isfinite(s) else np.full(n_reg, np.inf)
                    cap_m = peak_m * s if np.isfinite(s) else np.full(n_reg, np.inf)
                    for pol in POLICIES:
                        done, got, at_k, at_r, no_room = allocate(gates[pol], prios[pol], net, dest, hours, end_h,
                                                                  cores, mem, cap_c, cap_m)
                        if on_alloc is not None:
                            vv = np.nonzero(done)[0]
                            kk, rr = at_k[vv], at_r[vv]
                            on_alloc({"power_basis": basis, "workload_class": cls, "e_net_kwh_per_gb": e_net,
                                      "headroom": s, "policy": pol},
                                     {"sample_row": np.nonzero(sel)[0][vv], "home": src[vv],
                                      "check_h": hours[kk, vv], "dest": dest[kk, rr, vv],
                                      "switch_h": hours[kk, vv] + dur[vv], "v_gb": v_gb[vv],
                                      "e_srv_kwh": e_srv[vv], "c_mig_g": c_mig[kk, rr, vv], "net_g": got[vv],
                                      "baseline_g": baseline.sum(), "home_all": home_all})
                        nm = int(done.sum())
                        rows.append({
                            "seed": seed, "power_basis": basis, "workload_class": cls, "k": round(cdef["k"], 4),
                            "bandwidth_gbps": BANDWIDTH_GBPS, "e_net_kwh_per_gb": e_net,
                            "headroom": s, "policy": pol, "proposals": n, "migrated": nm,
                            "share_migrated": nm / n, "baseline_kg": baseline.sum() / 1000,
                            "net_kg": got.sum() / 1000,
                            "net_pct_of_baseline": 100 * got.sum() / baseline.sum() if baseline.sum() > 0 else np.nan,
                            "redirected": int((at_r > 0).sum()), "checks_without_room": no_room,
                            "loss_kg": got[got < 0].sum() / 1000,
                        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- validation

def validate(sample, ci, ci_pairs, seed, pue, km, acct_end_h, planned):
    """Unlimited headroom must equal policy_offline.evaluate on the same sample."""
    fp = {key: FastPair(pr) for key, pr in ci_pairs.items()}
    off = evaluate(sample, ci, fp, [seed], pue, km, acct_end_h)
    off = off[(off["group"] == "all") & (off["bandwidth_gbps"] == BANDWIDTH_GBPS)]
    mine = planned[(planned["seed"] == seed) & np.isinf(planned["headroom"])]
    worst = 0.0
    for pol, key in OFFLINE_NAMES.items():
        o = off[(off["policy"] == key[0]) & (off["parameter"] == key[1]) & (off["checks"] == key[2])
                & (off["ci_knowledge"] == key[3])]
        m = mine[mine["policy"] == pol]
        j = o.merge(m, on=["power_basis", "workload_class", "e_net_kwh_per_gb"], suffixes=("_off", "_cap"))
        if len(j) != len(POWER_BASES) * len(CLASSES) * len(E_NET_KWH_PER_GB):
            fail(f"validation: {pol} matched {len(j)} cells")
        diff = (j["net_kg_off"] - j["net_kg_cap"]).abs().max()
        mig = (j["migrated_off"] - j["migrated_cap"]).abs().max()
        worst = max(worst, diff)
        print(f"  validation seed {seed}, {pol}: max |net difference| {diff:.3e} kg, max migrated difference {mig}")
        if diff > 1e-6 or mig != 0:
            fail(f"validation failed for {pol}: unlimited headroom does not reproduce policy_offline.py")
    return worst


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Capacity-limited migration planner for Paper C.")
    ap.add_argument("--vmtable", required=True)
    ap.add_argument("--has-header", action="store_true")
    ap.add_argument("--vm-format", choices=["azure", "huawei"], default="azure")
    ap.add_argument("--assumed-cpu", type=float)
    ap.add_argument("--carboncast-dir", required=True)
    ap.add_argument("--regions", default="PJM,CISO,ERCO,BPAT")
    ap.add_argument("--ci-basis", choices=["lifecycle", "direct"], default="lifecycle")
    ap.add_argument("--ci-start", required=True)
    ap.add_argument("--split", choices=["train", "eval"], default="train")
    ap.add_argument("--sample-size", type=int, required=True)
    ap.add_argument("--headroom", default="0.25,0.5,1.0,inf")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--pue", type=float, default=1.0)
    ap.add_argument("--validate", action="store_true",
                    help="check that unlimited headroom reproduces policy_offline.py on the same sample")
    ap.add_argument("--out", default=os.path.join("results", "paper-c"))
    args = ap.parse_args()

    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    headrooms = [float(x) for x in args.headroom.split(",")]
    if any(h <= 0 for h in headrooms):
        fail("headroom values must be positive")
    if args.validate and not any(math.isinf(h) for h in headrooms):
        fail("--validate needs inf among the headroom values")
    start = pd.Timestamp(args.ci_start)
    if start != start.floor("h"):
        fail("--ci-start must be on the hour")
    if args.vm_format == "huawei":
        if args.assumed_cpu is None or not 0 <= args.assumed_cpu <= 100:
            fail("--vm-format huawei needs --assumed-cpu between 0 and 100")
        def load(sp):
            return load_huawei(args.vmtable, sp, args.assumed_cpu)
        workload = f"huawei-cpu{args.assumed_cpu:g}"
    else:
        if args.assumed_cpu is not None:
            fail("--assumed-cpu applies to the Huawei trace only")
        def load(sp):
            return load_vms(args.vmtable, args.has_header, sp)
        workload = "azure"

    train_vms, trace_end_s = load("train")
    km = fit_survival(train_vms)
    vms = train_vms if args.split == "train" else load(args.split)[0]
    del train_vms
    trace_hours = int(np.ceil(trace_end_s / 3600.0))
    ci = load_ci(args.carboncast_dir, regions, args.ci_basis, start, trace_hours)
    pairs = build_pairs(ci)
    acct_end_h = min(trace_hours, SPLIT_S / 3600.0) if args.split == "train" else float(trace_hours)
    label = (f"{workload}-{'-'.join(r.lower() for r in regions)}-{args.ci_basis}-{start:%Y%m%d}"
             f"-n{args.sample_size}-{args.split}")
    os.makedirs(args.out, exist_ok=True)
    print(f"Regions {regions}; split {args.split}; {len(vms):,} VMs in split; sample {args.sample_size:,}; "
          f"headroom {headrooms}")

    parts = []
    for seed in seeds:
        t = time.time()
        sample = sample_vms(vms, args.sample_size, seed)
        res = run_seed(sample, ci, pairs, seed, args.pue, km, acct_end_h, headrooms)
        parts.append(res)
        print(f"seed {seed}: {time.time() - t:.1f} s")
        if args.validate:
            validate(sample, ci, pairs, seed, args.pue, km, acct_end_h, res)
    out = pd.concat(parts, ignore_index=True)
    f = os.path.join(args.out, f"rq3-capacity-{label}.csv")
    out.to_csv(f, index=False)
    head = out[out["power_basis"] == "attributed"].groupby(
        ["workload_class", "e_net_kwh_per_gb", "headroom", "policy"])["net_pct_of_baseline"].mean().unstack("policy")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(head[head.index.get_level_values(0).isin(["idle", "specweb"])].round(2).to_string())
    print(f"Wrote {f}")


if __name__ == "__main__":
    main()
