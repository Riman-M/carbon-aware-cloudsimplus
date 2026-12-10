"""Placement baseline for Paper C (simulator stage, design note of 10 Dec 2026).

Crosses two placement rules with five migration rules on the same VM samples and
seeds as capacity_planner.py, with one room rule for every arm:

  placement  random   each VM's drawn home region (the draw of first_proposals)
             carbon   the region with the lowest intensity at the arrival hour
  migration  none, all, p2, p3, oracle (frozen at paper-c-policies-frozen; the
             region a VM was placed in is its home for proposals, checks and gates)

Room rule:
  - A region holds (1 + s) times its peak demand with every VM at its random
    home (cores and memory, hourly), for that seed. s = inf means no limit.
  - Every VM present counts: placed VMs and migrants alike. A VM occupies the
    hours from floor(start) to ceil(end), as in capacity_planner.home_peaks.
    At hourly resolution a VM is held in one region per hour: a migrant
    leaves its source and is held in its destination from the check hour, so
    the transfer is not counted twice.
  - Each placement rule ranks the regions for an arriving VM: random placement
    puts the drawn home first and the other regions in a random order drawn
    once per seed; carbon placement ranks by intensity at the arrival hour,
    ties in list order. The VM goes to the first region in its ranking that
    has room. An arrival that fits nowhere stops the run.
  - Within an hour: ended VMs leave, then the checks due at that hour are
    served in the frozen order (EV estimate, or realized saving for the
    oracle, largest first), then the hour's arrivals are placed in creation
    order.

Emissions are VM-level, as in the frozen code: a VM's power times the intensity
of the region it runs in over its life, minus the net saving of its migration.
Savings are reported against random placement with no migration, over the whole
life of every sampled VM. The frozen-style columns (proposals, baseline_kg,
net_kg) are kept so that the random arms can be compared with the frozen runs.

Checks (design note):
  1. random placement at unlimited headroom reproduces the frozen capacity runs
     (--frozen-dir), all migration rules;
  2. where one region is the cleanest in every hour, carbon placement at
     unlimited headroom puts every VM there and no arm migrates;
  3. no arrival fails to fit (the run stops if one does);
  4. capacity is never exceeded: asserted while placing and checked again from
     the logged intervals after every cell.

Usage:
    python scripts\\placement_planner.py --vmtable data\\AzureVMTraces\\vmtable_with_header.csv --has-header
        --carboncast-dir data\\carboncast --ci-start 2021-01-04T00:00 --split train --sample-size 50000
        --frozen-dir results\\paper-c\\capacity-train-main [--headroom 0.25,0.5,1.0,inf]
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

from capacity_planner import BANDWIDTH_GBPS, P2_H, P3_Q, G_at, candidates, home_peaks, pair_tables, sample_vms
from payback_offline import (CLASSES, E_NET_KWH_PER_GB, POWER_BASES, SPLIT_S, build_pairs, fail,
                             first_proposals, load_ci, load_huawei, load_vms, migration, vm_kw)
from policy_offline import TRAILING_H, check_schedule, fit_survival, survival_weight_table

PLACEMENTS = ("random", "carbon")
MIGRATING = ("all", "p2", "p3", "oracle")
POLICIES = ("none",) + MIGRATING
FROZEN_COMPARE = ("proposals", "migrated", "baseline_kg", "net_kg", "redirected", "checks_without_room",
                  "loss_kg")


# ---------------------------------------------------------------- proposals for any home

def next_cleaner_hour(ci):
    """nxt[r, h]: first hour >= h at which region r is not the cleanest (as in first_proposals)."""
    n_reg, H = ci.shape
    cleaner = ci.min(axis=0)[None, :] < ci
    nxt = np.full((n_reg, H + 1), H, dtype=int)
    for h in range(H - 1, -1, -1):
        nxt[:, h] = np.where(cleaner[:, h], h, nxt[:, h + 1])
    return nxt


def proposals_for_home(vms, nxt, home):
    """first_proposals with a given home for every VM: the same decision hour, without the random draw."""
    H = nxt.shape[1] - 1
    first_epoch = np.minimum(np.floor(vms["start_h"].to_numpy()).astype(int) + 1, H)
    t_dec = nxt[home, first_epoch]
    return pd.DataFrame({"home": home, "t_dec": t_dec, "alive_at_decision": t_dec < vms["end_h"].to_numpy()})


# ---------------------------------------------------------------- one home region

class Geometry:
    """Checks, destinations and intensity terms for every VM placed in region r (run_seed's first half)."""

    def __init__(self, vms, ci, nxt, r, km):
        n_reg, H = ci.shape
        n = len(vms)
        prop = proposals_for_home(vms, nxt, np.full(n, r))
        sel = prop["alive_at_decision"].to_numpy()
        self.r = r
        self.idx = np.nonzero(sel)[0]
        self.pos = np.full(n, -1)
        self.pos[self.idx] = np.arange(len(self.idx))
        self.n = len(self.idx)
        if self.n == 0:
            return
        p = prop[sel].reset_index(drop=True)
        v = vms[sel].reset_index(drop=True)
        self.src, self.t0 = p["home"].to_numpy(), p["t_dec"].to_numpy()
        self.end_h = v["end_h"].to_numpy()
        self.start_h = v["start_h"].to_numpy()
        self.s0 = np.floor(self.start_h).astype(int)
        self.mem = v["mem_gb"].to_numpy(dtype=float)
        self.hours, self.valid, _ = check_schedule(p, v, ci)
        K = self.hours.shape[0]
        R = n_reg - 1
        self.dest = candidates(ci, self.src, self.hours, self.valid)
        self.has = self.dest >= 0
        self.dsafe = np.where(self.has, self.dest, 0)
        self.ages = self.hours - self.start_h[None, :]
        self.s_age = km(self.ages)
        prefix = np.concatenate([np.zeros((n_reg, 1)), np.cumsum(ci, axis=1)], axis=1)
        span = np.minimum(self.hours, TRAILING_H)
        src, hours, dsafe = self.src, self.hours, self.dsafe
        ci_src = ci[src[None, :], hours]
        ci_dst = ci[dsafe, hours[:, None, :]]
        self.ibar = 0.5 * (ci_src[:, None, :] + ci_dst)
        tr_src = (prefix[src[None, :], hours] - prefix[src[None, :], hours - span]) / span
        tr_dst = (prefix[dsafe, hours[:, None, :]] - prefix[dsafe, (hours - span)[:, None, :]]) / span[:, None, :]
        self.trailing = tr_src[:, None, :] - tr_dst
        self.src3 = np.broadcast_to(src[None, None, :], (K, R, self.n))
        self.end3 = np.broadcast_to(self.end_h[None, None, :], (K, R, self.n))
        j_end = np.minimum(np.floor(self.end_h).astype(int), H - 1)
        self.base_int = (prefix[src, j_end] + (self.end_h - j_end) * ci[src, j_end]) - prefix[src, self.t0]
        self.dest_list = self.dest.tolist()
        self.K, self.R = K, R


def tables(g, p_kw_all, pue, cdef, e_net, km, acct_end_h, Gm, gm, s_hour, life_table):
    """Gates, priorities and net savings for one cell (run_seed's inner loop, same operations)."""
    K, R, n = g.K, g.R, g.n
    p_kw = p_kw_all[g.idx]
    hours, valid, has, dsafe, ages, s_age = g.hours, g.valid, g.has, g.dsafe, g.ages, g.s_age
    end_h, trailing = g.end_h, g.trailing
    v_gb, e_srv, dur = migration(g.mem, cdef["k"], BANDWIDTH_GBPS)
    a = hours + dur[None, :]
    inw = valid & (a < acct_end_h)
    ja = np.floor(np.where(inw, a, 0)).astype(int)
    life = np.zeros((K, n))
    life[inw] = (s_hour[(ja - g.s0[None, :])[inw]] * (ja + 1 - a)[inw]
                 + life_table[np.broadcast_to(g.s0, (K, n))[inw], (ja + 1)[inw]])
    a3 = np.broadcast_to(a[:, None, :], (K, R, n))
    c_mig = (e_srv * pue + e_net * v_gb)[None, None, :] * g.ibar
    with np.errstate(divide="ignore", invalid="ignore"):
        rise = np.where(p_kw[None, None, :] > 0, c_mig / (p_kw * pue)[None, None, :], np.inf)
    live = has & (end_h[None, None, :] > a[:, None, :])
    gain = np.zeros((K, R, n))
    gain[live] = (G_at(Gm, gm, g.src3[live], dsafe[live], g.end3[live])
                  - G_at(Gm, gm, g.src3[live], dsafe[live], a3[live]))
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
    return {
        "gates": {"all": all_gate, "p2": p2_gate, "p3": p3_gate, "oracle": oracle_gate},
        "prios": {"all": ev_est[:, 0, :], "p2": ev_est[:, 0, :], "p3": ev_est[:, 0, :], "oracle": net[:, 0, :]},
        "net": net, "dur": dur, "baseline": p_kw * pue * g.base_int,
    }


def events(geoms, tabs, pol, H):
    """Every possible check of every home region, in the frozen serving order (hour, priority, VM)."""
    parts = []
    for g, t in zip(geoms, tabs):
        if g.n == 0:
            continue
        possible = t["gates"][pol].any(axis=1)
        kk, jj = np.nonzero(possible)
        parts.append((g.hours[kk, jj], t["prios"][pol][kk, jj], g.idx[jj], kk, jj, np.full(len(kk), g.r)))
    if not parts:
        e = np.zeros(0, int)
        return {"VG": e, "VAR": e, "KK": [], "JJ": [], "bounds": np.zeros(H + 2, int)}
    hrs, pr, vg, kk, jj, var = (np.concatenate(x) for x in zip(*parts))
    order = np.lexsort((vg, -pr, hrs))
    hrs = hrs[order]
    if (hrs >= H).any():
        fail("a check falls outside the carbon window")
    return {"VG": vg[order], "VAR": var[order], "KK": kk[order].tolist(), "JJ": jj[order].tolist(),
            "bounds": np.searchsorted(hrs, np.arange(H + 2))}


# ---------------------------------------------------------------- simulation of one cell

class Static:
    """Per-seed quantities shared by every cell."""

    def __init__(self, vms, ci, random_home, seed):
        n_reg, H = ci.shape
        self.n, self.n_reg, self.H = len(vms), n_reg, H
        start_h, end_h = vms["start_h"].to_numpy(), vms["end_h"].to_numpy()
        if (np.diff(start_h) < 0).any():
            fail("the sample is not in creation order")
        self.s0 = np.floor(start_h).astype(int)
        self.rel = np.ceil(end_h).astype(int)
        if (self.rel > H).any():
            fail("a VM ends after the carbon window")
        self.cores = vms["vcpu"].to_numpy().astype(np.int64)
        self.mem = vms["mem_gb"].to_numpy().astype(np.int64)
        self.occupies = self.rel > self.s0                       # VMs of zero length hold no hour
        self.order = np.argsort(ci, axis=0, kind="stable")      # region ranking per hour, cleanest first
        self.random_home = random_home
        keys = np.random.default_rng([seed, 2]).random((self.n, n_reg))
        keys[np.arange(self.n), random_home] = -1.0
        self.random_rank = np.argsort(keys, axis=1, kind="stable")
        occ_idx = np.nonzero(self.occupies)[0]
        self.arr_bounds = np.searchsorted(self.s0[occ_idx], np.arange(H + 2))
        self.arr_idx = occ_idx
        self.arr_c = np.bincount(self.s0[occ_idx], weights=self.cores[occ_idx], minlength=H + 1)
        self.arr_m = np.bincount(self.s0[occ_idx], weights=self.mem[occ_idx], minlength=H + 1)
        self.arr_home_c = np.zeros((H + 1, n_reg))
        self.arr_home_m = np.zeros((H + 1, n_reg))
        np.add.at(self.arr_home_c, (self.s0[occ_idx], random_home[occ_idx]), self.cores[occ_idx])
        np.add.at(self.arr_home_m, (self.s0[occ_idx], random_home[occ_idx]), self.mem[occ_idx])
        rel_order = occ_idx[np.argsort(self.rel[occ_idx], kind="stable")]
        self.rel_order = rel_order
        self.rel_bounds = np.searchsorted(self.rel[rel_order], np.arange(H + 2))
        # VMs that hold no hour take the first region of their ranking
        self.zero_place = np.where(self.occupies, -1, random_home)
        self.zero_place_carbon = np.where(self.occupies, -1, self.order[0, np.minimum(self.s0, H - 1)])
        self.cores_l, self.mem_l = self.cores.tolist(), self.mem.tolist()


def simulate(st, placement, cap_c, cap_m, geoms, tabs, ev, gate_flat):
    """One cell: place arrivals and serve checks hour by hour under the room rule."""
    n, n_reg, H = st.n, st.n_reg, st.H
    occ_c = [0] * n_reg
    occ_m = [0] * n_reg
    capc, capm = list(cap_c), list(cap_m)
    place = (st.zero_place if placement == "random" else st.zero_place_carbon).copy()
    loc = place.copy()
    done = np.zeros(n, bool)
    moves = []                                     # (v, source, j, k, rank, destination, hour)
    no_room = 0
    off_first = 0
    cl, ml = st.cores_l, st.mem_l
    if ev is not None:
        VG, VAR, KK, JJ, bounds = ev["VG"], ev["VAR"], ev["KK"], ev["JJ"], ev["bounds"]
    for h in range(H + 1):
        # ended VMs leave
        a, b = st.rel_bounds[h], st.rel_bounds[h + 1]
        if b > a:
            vs = st.rel_order[a:b]
            subc = np.bincount(loc[vs], weights=st.cores[vs], minlength=n_reg)
            subm = np.bincount(loc[vs], weights=st.mem[vs], minlength=n_reg)
            for r in range(n_reg):
                occ_c[r] -= int(round(subc[r]))
                occ_m[r] -= int(round(subm[r]))
        # checks due at this hour
        if ev is not None and h < H:
            a, b = bounds[h], bounds[h + 1]
            if b > a:
                live = np.nonzero((place[VG[a:b]] == VAR[a:b]) & ~done[VG[a:b]])[0] + a
                for e in live.tolist():
                    v = int(VG[e])
                    if done[v]:
                        continue
                    r = int(VAR[e])
                    k, j = KK[e], JJ[e]
                    g = geoms[r]
                    c, m = cl[v], ml[v]
                    chosen = -1
                    row = g.dest_list[k]
                    for rr in range(g.R):
                        d = row[rr][j]
                        if d < 0:
                            break
                        if occ_c[d] + c <= capc[d] and occ_m[d] + m <= capm[d]:
                            chosen = rr
                            break
                    if chosen < 0:
                        no_room += 1
                        continue
                    if not gate_flat[r][(k * g.R + chosen) * g.n + j]:
                        continue
                    d = row[chosen][j]
                    occ_c[d] += c
                    occ_m[d] += m
                    occ_c[r] -= c
                    occ_m[r] -= m
                    if occ_c[d] > capc[d] or occ_m[d] > capm[d]:
                        fail("capacity exceeded by a migrant")
                    loc[v] = d
                    done[v] = True
                    moves.append((v, r, j, k, chosen, d, h))
        # arrivals of this hour
        a, b = st.arr_bounds[h], st.arr_bounds[h + 1]
        if b > a:
            vs = st.arr_idx[a:b]
            if placement == "carbon":
                r0 = int(st.order[0, min(h, H - 1)])
                if occ_c[r0] + st.arr_c[h] <= capc[r0] and occ_m[r0] + st.arr_m[h] <= capm[r0]:
                    place[vs] = r0
                    occ_c[r0] += int(round(st.arr_c[h]))
                    occ_m[r0] += int(round(st.arr_m[h]))
                    bulk = True
                else:
                    bulk = False
            else:
                fits = all(occ_c[r] + st.arr_home_c[h, r] <= capc[r] and occ_m[r] + st.arr_home_m[h, r] <= capm[r]
                           for r in range(n_reg))
                if fits:
                    place[vs] = st.random_home[vs]
                    for r in range(n_reg):
                        occ_c[r] += int(round(st.arr_home_c[h, r]))
                        occ_m[r] += int(round(st.arr_home_m[h, r]))
                    bulk = True
                else:
                    bulk = False
            if not bulk:
                rank_c = st.order[:, min(h, H - 1)].tolist()
                for v in vs.tolist():
                    ranking = rank_c if placement == "carbon" else st.random_rank[v].tolist()
                    c, m = cl[v], ml[v]
                    for i, r in enumerate(ranking):
                        if occ_c[r] + c <= capc[r] and occ_m[r] + m <= capm[r]:
                            break
                    else:
                        fail(f"check 3 failed: an arrival at hour {h} ({c} cores, {m} GB) fits in no region "
                             f"under {placement} placement")
                    place[v] = r
                    occ_c[r] += c
                    occ_m[r] += m
                    if i > 0:
                        off_first += 1
            loc[vs] = place[vs]
    if any(occ_c) or any(occ_m):
        fail("occupancy did not return to zero at the end of the window")
    if (place < 0).any():
        fail("a VM was not placed")
    return place, moves, no_room, off_first


def occupancy_check(st, place, moves, cap_c, cap_m):
    """Check 4: rebuild hourly occupancy from the logged intervals and compare with capacity."""
    n_reg, H = st.n_reg, st.H
    occ = np.nonzero(st.occupies)[0]
    for w, cap in ((st.cores, cap_c), (st.mem, cap_m)):
        diff = np.zeros((n_reg, H + 2))
        np.add.at(diff, (place[occ], st.s0[occ]), w[occ])
        np.add.at(diff, (place[occ], st.rel[occ]), -w[occ])
        if moves:
            mv = np.array([(x[0], x[1], x[5], x[6]) for x in moves])
            v, r, d, h = mv.T
            np.add.at(diff, (r, h), -w[v])                 # the VM leaves its source at the check hour
            np.add.at(diff, (r, st.rel[v]), w[v])
            np.add.at(diff, (d, h), w[v])                  # and is held in its destination from then on
            np.add.at(diff, (d, st.rel[v]), -w[v])
        level = np.cumsum(diff, axis=1)
        if (level < -1e-9).any() or (level[:, -1] != 0).any():
            fail("check 4 failed: rebuilt occupancy is negative or does not close")
        if (level.max(axis=1) > np.asarray(cap) + 1e-9).any():
            fail("check 4 failed: rebuilt occupancy exceeds capacity")


# ---------------------------------------------------------------- one seed

def run_seed(vms, ci, pairs, seed, pue, km, acct_end_h, headrooms):
    n_reg, H = ci.shape
    n = len(vms)
    prop = first_proposals(vms, ci, seed)
    random_home = prop["home"].to_numpy()
    nxt = next_cleaner_hour(ci)
    mine = proposals_for_home(vms, nxt, random_home)
    if not (np.array_equal(mine["t_dec"].to_numpy(), prop["t_dec"].to_numpy())
            and np.array_equal(mine["alive_at_decision"].to_numpy(), prop["alive_at_decision"].to_numpy())):
        fail("proposals_for_home does not reproduce first_proposals")
    peak_c, peak_m = home_peaks(vms, random_home, n_reg, H)
    st = Static(vms, ci, random_home, seed)
    geoms = [Geometry(vms, ci, nxt, r, km) for r in range(n_reg)]
    s_hour = km(np.arange(H + 1) + 0.5)
    life_table = survival_weight_table((np.arange(H) < acct_end_h).astype(float), s_hour, H)
    prefix = np.concatenate([np.zeros((n_reg, 1)), np.cumsum(ci, axis=1)], axis=1)
    Gm, gm = pair_tables(pairs, n_reg, H)

    def integral(x):
        j = np.minimum(np.floor(x).astype(int), H - 1)
        return prefix[:, j] + (x - j)[None, :] * ci[:, j]
    life_int = integral(vms["end_h"].to_numpy()) - integral(vms["start_h"].to_numpy())   # (n_reg, n)
    p_kw = {b: vm_kw(vms["avg_cpu"].to_numpy(), vms["vcpu"].to_numpy(), b) for b in POWER_BASES}
    ref = {b: (p_kw[b] * pue * life_int[random_home, np.arange(n)]).sum() for b in POWER_BASES}
    always = [r for r in range(n_reg) if (st.order[0] == r).all()]

    caps = {}
    for s in headrooms:
        caps[s] = ((1 + s) * peak_c, (1 + s) * peak_m) if np.isfinite(s) else (np.full(n_reg, np.inf),) * 2

    def row_for(basis, cls, e_net, s, plc, pol, place, moves, no_room, off_first, tabs):
        e_place = (p_kw[basis] * pue * life_int[place, np.arange(n)]).sum()
        nets = np.array([tabs[r]["net"][k, rank, j] for (_, r, j, k, rank, _, _) in moves]) if moves else np.zeros(0)
        net = nets.sum()
        emis = e_place - net
        props, base = 0, 0.0
        for g in geoms:
            if g.n == 0:
                continue
            at = place[g.idx] == g.r
            props += int(at.sum())
            base += (p_kw[basis][g.idx][at] * pue * g.base_int[at]).sum()
        return {
            "seed": seed, "power_basis": basis, "workload_class": cls, "k": round(CLASSES[cls]["k"], 4),
            "bandwidth_gbps": BANDWIDTH_GBPS, "e_net_kwh_per_gb": e_net, "headroom": s,
            "placement": plc, "policy": pol, "vms": n, "proposals": props, "migrated": len(moves),
            "share_migrated": len(moves) / n, "ref_kg": ref[basis] / 1000, "emissions_kg": emis / 1000,
            "saving_kg": (ref[basis] - emis) / 1000, "saving_pct_of_ref": 100 * (ref[basis] - emis) / ref[basis],
            "placement_saving_kg": (ref[basis] - e_place) / 1000, "net_kg": net / 1000,
            "loss_kg": nets[nets < 0].sum() / 1000, "redirected": sum(1 for x in moves if x[4] > 0),
            "checks_without_room": no_room, "arrivals_off_first": off_first, "baseline_kg": base / 1000,
            "net_pct_of_baseline": 100 * net / base if base > 0 else np.nan,
        }

    rows = []
    # no migration: the result does not depend on the workload class or network energy
    for s in headrooms:
        for plc in PLACEMENTS:
            place, moves, no_room, off_first = simulate(st, plc, *caps[s], geoms, None, None, None)
            occupancy_check(st, place, moves, *caps[s])
            if plc == "random" and (off_first or not np.array_equal(place, random_home)):
                fail("random placement without migration moved an arrival off its home")
            if plc == "carbon" and np.isinf(s) and always and not (place == always[0]).all():
                fail("check 2 failed: carbon placement at unlimited headroom left the always-cleanest region")
            for basis in POWER_BASES:
                for cls in CLASSES:
                    for e_net in E_NET_KWH_PER_GB:
                        rows.append(row_for(basis, cls, e_net, s, plc, "none", place, [], 0, off_first,
                                            [None] * n_reg))
    for basis in POWER_BASES:
        for cls, cdef in CLASSES.items():
            for e_net in E_NET_KWH_PER_GB:
                tabs = [tables(g, p_kw[basis], pue, cdef, e_net, km, acct_end_h, Gm, gm, s_hour, life_table)
                        if g.n else None for g in geoms]
                for pol in MIGRATING:
                    ev = events(geoms, tabs, pol, H)
                    gflat = [t["gates"][pol].ravel().tolist() if t is not None else None for t in tabs]
                    for s in headrooms:
                        for plc in PLACEMENTS:
                            place, moves, no_room, off_first = simulate(st, plc, *caps[s], geoms, tabs, ev, gflat)
                            occupancy_check(st, place, moves, *caps[s])
                            if plc == "carbon" and np.isinf(s) and always and (moves or (place != always[0]).any()):
                                fail(f"check 2 failed for {pol}: moves or placements outside the always-cleanest "
                                     "region at unlimited headroom")
                            rows.append(row_for(basis, cls, e_net, s, plc, pol, place, moves, no_room, off_first,
                                                tabs))
    return pd.DataFrame(rows), always


# ---------------------------------------------------------------- check 1

def check_frozen(out, frozen_file):
    """Random placement at unlimited headroom must equal the frozen capacity runs."""
    if not os.path.isfile(frozen_file):
        fail(f"check 1: frozen capacity file {frozen_file} not found")
    fz = pd.read_csv(frozen_file)
    fz = fz[np.isinf(fz["headroom"]) & fz["seed"].isin(out["seed"].unique())]
    mine = out[(out["placement"] == "random") & np.isinf(out["headroom"]) & (out["policy"] != "none")]
    key = ["seed", "power_basis", "workload_class", "e_net_kwh_per_gb", "policy"]
    j = mine.merge(fz, on=key, suffixes=("", "_frozen"))
    if len(j) != len(mine) or len(j) != len(fz):
        fail(f"check 1: {len(j)} matched rows, {len(mine)} here and {len(fz)} in {frozen_file}")
    worst = {}
    for c in FROZEN_COMPARE:
        diff = (j[c] - j[c + "_frozen"]).abs().max()
        worst[c] = diff
        tol = 1e-6 if c.endswith("_kg") else 0
        if diff > tol:
            fail(f"check 1 failed: {c} differs from the frozen run by {diff}")
    print(f"  check 1 passed on {len(j)} rows: " + ", ".join(f"{c} {v:.1e}" for c, v in worst.items()))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Placement baseline for Paper C.")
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
    ap.add_argument("--frozen-dir", help="folder of the frozen capacity runs for check 1")
    ap.add_argument("--out", default=os.path.join("results", "paper-c"))
    args = ap.parse_args()

    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    seeds = [int(s) for s in args.seeds.split(",")]
    headrooms = [float(x) for x in args.headroom.split(",")]
    if any(h < 0 for h in headrooms):
        fail("headroom values must not be negative")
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
    f = os.path.join(args.out, f"rq3-placement-{label}.csv")
    print(f"Regions {regions}; split {args.split}; {len(vms):,} VMs in split; sample {args.sample_size:,}; "
          f"headroom {headrooms}")

    parts = []
    for seed in seeds:
        t = time.time()
        sample = sample_vms(vms, args.sample_size, seed)
        res, always = run_seed(sample, ci, pairs, seed, args.pue, km, acct_end_h, headrooms)
        parts.append(res)
        print(f"seed {seed}: {time.time() - t:.1f} s")
    out = pd.concat(parts, ignore_index=True)
    print("  checks 3 and 4 passed: every arrival fitted and no region exceeded its capacity in any hour")
    if always:
        print(f"  check 2 passed: {regions[always[0]]} is the cleanest region in every hour; at unlimited headroom "
              "carbon placement put every VM there and no arm migrated")
    else:
        print("  check 2 not applicable: no region is the cleanest in every hour")
    if args.frozen_dir:
        check_frozen(out, os.path.join(args.frozen_dir, f"rq3-capacity-{label}.csv"))
    out.to_csv(f, index=False)
    head = out[(out["power_basis"] == "attributed") & (out["e_net_kwh_per_gb"] == 0.004)
               & out["workload_class"].isin(["idle", "specweb"])]
    head = head.groupby(["workload_class", "headroom", "placement", "policy"])["saving_pct_of_ref"].mean()
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(head.unstack("policy").round(2).to_string())
    print(f"Wrote {f}")


if __name__ == "__main__":
    main()
