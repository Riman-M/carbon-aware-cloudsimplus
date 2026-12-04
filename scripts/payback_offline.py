"""Offline carbon payback analysis of VM live migration for Paper C.

Answers RQ1 (break-even of a single migration), RQ2 (how many of the
migrations a carbon-driven rule proposes pay back before the VM ends) and
RQ5 (how much of that saving survives a downtime limit on interactive VMs)
without the simulator. Capacity limits are not modelled here.

Inputs, all real:
  * Azure Public Dataset 2019 VM table (vmtable.csv.gz or an uncompressed copy).
    The VM category (Interactive, Delay-insensitive, Unknown) marks criticality.
  * Or, with --vm-format huawei, the Huawei Cloud Huawei-East-1 trace
    (github.com/huaweicloud/vm-placement-dataset, CC-BY-NC; cite Sheng et al.,
    arXiv 2112.04785): one row per creation or deletion event with exact core
    and memory counts. It records neither CPU utilisation nor a workload
    category, so --assumed-cpu sets the utilisation used for VM power and RQ5
    is not run. Its README notes that some small VM types share physical cores
    at 1/4 to 1/2; that sharing is not modelled.
  * CarbonCast hourly carbon intensity: <dir>/<REGION>_<basis>_emissions.csv
    (flat folder) or <dir>/<REGION>/<REGION>_<basis>_emissions.csv (layout of
    the CarbonCast repository "data" folder).
  * Host power: SPECpower_ssj2008 result power_ssj2008-20240716-01419,
    Dell PowerEdge XR8620T, Intel Xeon Gold 6433N (32 cores, 64 threads).
  * Migration measurements: Liu et al., Cluster Computing 16 (2013) 249-264.
    Eq. 17: E = 0.512 V + 20.165 (joules; V in MB of migration traffic;
    source plus destination hosts; switch energy excluded). Figs. 10, 11
    and 12: latency, downtime and traffic of a 1 GB VM under five workloads
    on Xen 3.4.1 over Ethernet capped at 400 to 800 Mbit/s.

Workload classes. Each class carries two numbers taken from Liu et al.:
  k        traffic factor = measured traffic / 1024 MB (Fig. 12)
  hot      size of the final stop-and-copy round, from the measured downtime
           (Fig. 11) less the 20 ms resume time stated in the paper, times
           the effective link rate of that experiment (traffic / latency,
           Figs. 10 and 12)
Downtime of a migration at bandwidth B is hot / B + 20 ms. The hot set is
either held fixed (it belongs to the application) or scaled with memory
size; both are reported. Traffic and latency values are read off the charts;
downtime values are printed on Fig. 11.

Model, per migration from region s to region d decided at hour t:
  V      = k * memory (GB); traffic in MB = 1024 * V
  D      = transfer time = 8 V / bandwidth (h)
  C_mig  = (E_srv * PUE + e_net * V) * mean(I_s(t), I_d(t))           (g)
  saving = P_vm * PUE * integral of (I_s - I_d) from t + D onwards     (g)
  The migration pays back at the first time the saving reaches C_mig.

VM power: the VM is charged its share of hardware threads (vCPU / 64) of the
host power at the VM's average CPU utilisation. Basis "attributed" uses the
full host power; basis "dynamic" uses host power above active idle.

Arrival: each VM arrives in a home region drawn uniformly at random (seeded).
Decisions are taken on hour boundaries. The rule proposes a move at the first
decision hour at which some region is cleaner than the current one, to the
cleanest region at that hour. Each VM's first proposal is evaluated. Under a
downtime limit, a proposal for an Interactive VM whose downtime exceeds the
limit is refused and the VM stays where it is.

Held-out rule: the Azure trace is split at day 14 by VM creation time.
"train" uses VMs created before day 14, observed only up to day 14 (later
deletions are treated as censored at day 14). "eval" uses VMs created from
day 14 on. Keep to "train" until the full run.

Usage:
    python payback_offline.py --vmtable data\\AzureVMTraces\\vmtable_with_header.csv --has-header
        --carboncast-dir data\\carboncast --ci-start 2021-01-04T00:00
        [--regions PJM,CISO,ERCO,BPAT] [--ci-basis lifecycle] [--split train]
        [--seeds 1,2,3,4,5] [--pue 1.0] [--out results\\paper-c]
    python payback_offline.py --vm-format huawei --assumed-cpu 50
        --vmtable data\\huawei\\Huawei-East-1.csv --carboncast-dir data\\carboncast
        --ci-start 2021-01-04T00:00
"""

import argparse
import os

import numpy as np
import pandas as pd

# SPECpower_ssj2008 result 20240716-01419, average active power (W) by target load (%).
SPEC_LOAD = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=float)
SPEC_WATTS = np.array([230, 244, 260, 273, 301, 340, 372, 385, 400, 416, 420], dtype=float)
HOST_THREADS = 64

# Liu et al. (2013), Eq. 17, and the resume time stated in Section 3.
LIU_A_J_PER_MB = 0.512
LIU_B_J = 20.165
RESUME_S = 0.020

# Liu et al. (2013), 1 GB VM: traffic (MB, Fig. 12), latency (s, Fig. 10),
# downtime (ms, Fig. 11). Traffic and latency are chart readings.
LIU_WORKLOADS = {
    "idle":    {"traffic_mb": 1030.0, "latency_s": 15.0, "downtime_ms": 23.0},
    "tpcc":    {"traffic_mb": 1070.0, "latency_s": 15.0, "downtime_ms": 25.0},
    "dbench":  {"traffic_mb": 1270.0, "latency_s": 21.0, "downtime_ms": 124.0},
    "linpack": {"traffic_mb": 3280.0, "latency_s": 49.0, "downtime_ms": 914.0},
    "specweb": {"traffic_mb": 3600.0, "latency_s": 54.0, "downtime_ms": 1200.0},
}


def workload_classes():
    out = {}
    for name, w in LIU_WORKLOADS.items():
        rate = w["traffic_mb"] / w["latency_s"]
        out[name] = {"k": w["traffic_mb"] / 1024.0,
                     "hot_mb": (w["downtime_ms"] / 1000.0 - RESUME_S) * rate,
                     "lan_rate_mb_s": rate}
    return out


CLASSES = workload_classes()

# Factor levels from the design note.
E_NET_KWH_PER_GB = (0.0, 0.004, 0.06)
BANDWIDTH_GBPS = (0.1, 1.0, 10.0)
POWER_BASES = ("dynamic", "attributed")
DOWNTIME_CAPS_S = (0.1, 0.5, 1.0, 5.0)
HOT_SET_SCALING = ("fixed", "proportional")
CRITICAL_CATEGORY = "Interactive"
RQ1_HORIZON_H = 168
ENET_HORIZONS_H = (1, 6, 24, 168)
RQ1_MIN_TYPE_SHARE = 0.005

SPLIT_S = 14 * 86400
AZURE_TRACE_END_S = 2591400
CATEGORIES = ("Delay-insensitive", "Interactive", "Unknown")
VM_COLUMNS = ["vm_id", "subscription_id", "deployment_id", "created", "deleted",
              "max_cpu", "avg_cpu", "p95_max_cpu", "category", "core_bucket", "memory_bucket"]


def fail(msg):
    raise SystemExit(f"ERROR: {msg}")


# ---------------------------------------------------------------- inputs

def load_ci(cc_dir, regions, basis, start, hours):
    rows = []
    idx = pd.date_range(start, periods=hours, freq="h")
    for r in regions:
        name = f"{r}_{basis}_emissions.csv"
        candidates = [os.path.join(cc_dir, name), os.path.join(cc_dir, r, name)]
        found = [p for p in candidates if os.path.isfile(p)]
        if not found:
            fail(f"CarbonCast file for {r} not found; looked for {candidates[0]} and {candidates[1]}")
        if len(found) > 1:
            fail(f"two CarbonCast files for {r}: {found[0]} and {found[1]}; keep one")
        path = found[0]
        d = pd.read_csv(path)
        for col in ("UTC time", "carbon_intensity"):
            if col not in d.columns:
                fail(f"column '{col}' missing in {path}")
        t = pd.to_datetime(d["UTC time"], format="mixed")
        s = pd.Series(d["carbon_intensity"].to_numpy(dtype=float), index=t)
        if s.index.duplicated().any():
            fail(f"duplicate hours in {path}")
        missing = idx.difference(s.index)
        if len(missing):
            fail(f"{r}: {len(missing)} hours of the window are missing, first {missing[0]}")
        v = s.reindex(idx).to_numpy()
        if np.isnan(v).any() or (v < 0).any():
            fail(f"{r}: NaN or negative carbon intensity inside the window")
        rows.append(v)
    return np.vstack(rows)


def parse_bucket(series, name):
    out = series.str.replace(">", "", regex=False)
    try:
        return out.astype(int).to_numpy()
    except ValueError:
        fail(f"unexpected {name} bucket values: {sorted(series.unique())}")


def apply_split(df, split, trace_end_s):
    if split == "train":
        df = df[df["created"] < SPLIT_S].copy()
        end_s = SPLIT_S
    elif split == "eval":
        df = df[df["created"] >= SPLIT_S].copy()
        end_s = trace_end_s
    elif split == "full":
        end_s = trace_end_s
    else:
        fail(f"unknown split {split}")
    df["censored"] = df["deleted"] >= end_s
    df["end_h"] = np.minimum(df["deleted"].to_numpy(), end_s) / 3600.0
    df["start_h"] = df["created"] / 3600.0
    return df.reset_index(drop=True)


def load_huawei(path, split, assumed_cpu):
    """Pair creation and deletion events; a VM with no deletion runs to the trace end."""
    d = pd.read_csv(path)
    missing = {"vmid", "cpu", "memory", "time", "type"} - set(d.columns)
    if missing:
        fail(f"{path}: missing columns {sorted(missing)}")
    if d[["vmid", "cpu", "memory", "time", "type"]].isna().any().any():
        fail(f"{path}: missing values")
    bad_type = set(d["type"].unique()) - {0, 1}
    if bad_type:
        fail(f"{path}: unknown event types {sorted(bad_type)}")
    c = d[d["type"] == 0]
    x = d[d["type"] == 1]
    if c["vmid"].duplicated().any() or x["vmid"].duplicated().any():
        fail(f"{path}: a VM is created or deleted twice")
    orphans = set(x["vmid"]) - set(c["vmid"])
    if orphans:
        fail(f"{path}: {len(orphans)} deletions without a creation")
    trace_end_s = int(np.ceil(d["time"].max()))
    vm = c.set_index("vmid")[["cpu", "memory", "time"]].rename(columns={"time": "created"})
    vm = vm.join(x.set_index("vmid")[["time"]].rename(columns={"time": "deleted"}))
    vm["deleted"] = vm["deleted"].fillna(trace_end_s)
    if (vm["deleted"] < vm["created"]).any():
        fail(f"{path}: deletion before creation")
    df = pd.DataFrame({
        "created": vm["created"].to_numpy(dtype=float),
        "deleted": vm["deleted"].to_numpy(dtype=float),
        "avg_cpu": float(assumed_cpu),
        "category": "Unknown",
        "vcpu": vm["cpu"].to_numpy(dtype=int),
        "mem_gb": vm["memory"].to_numpy(dtype=int),
    })
    if (df["vcpu"] < 1).any() or (df["mem_gb"] < 1).any():
        fail(f"{path}: VM with fewer than one core or 1 GB")
    return apply_split(df, split, trace_end_s), trace_end_s


def load_vms(path, has_header, split):
    df = pd.read_csv(path, header=None, names=VM_COLUMNS, skiprows=1 if has_header else 0,
                     usecols=["created", "deleted", "avg_cpu", "category", "core_bucket", "memory_bucket"],
                     dtype={"created": np.int64, "deleted": np.int64, "avg_cpu": float,
                            "category": str, "core_bucket": str, "memory_bucket": str})
    if df.isna().any().any():
        fail("missing values in the VM table")
    if int(df["deleted"].max()) != AZURE_TRACE_END_S:
        fail(f"trace end is {int(df['deleted'].max())} s, expected {AZURE_TRACE_END_S} s")
    unknown_cat = set(df["category"].unique()) - set(CATEGORIES)
    if unknown_cat:
        fail(f"unexpected VM categories: {sorted(unknown_cat)}")
    df["vcpu"] = parse_bucket(df["core_bucket"], "core")
    df["mem_gb"] = parse_bucket(df["memory_bucket"], "memory")
    return apply_split(df, split, AZURE_TRACE_END_S), AZURE_TRACE_END_S


# ---------------------------------------------------------------- physics

def vm_kw(avg_cpu, vcpu, basis):
    host_w = np.interp(avg_cpu, SPEC_LOAD, SPEC_WATTS)
    if basis == "dynamic":
        host_w = host_w - SPEC_WATTS[0]
    return (vcpu / HOST_THREADS) * host_w / 1000.0


def migration(mem_gb, k, bw_gbps):
    v_gb = k * mem_gb
    e_srv_kwh = (LIU_A_J_PER_MB * 1024.0 * v_gb + LIU_B_J) / 3.6e6
    dur_h = 8.0 * v_gb / bw_gbps / 3600.0
    return v_gb, e_srv_kwh, dur_h


def downtime_s(mem_gb, cls, bw_gbps, scaling):
    hot = CLASSES[cls]["hot_mb"] * (np.asarray(mem_gb, dtype=float) if scaling == "proportional" else 1.0)
    hot = np.minimum(hot, 1024.0 * np.asarray(mem_gb, dtype=float))
    rate_mb_s = bw_gbps * 1000.0 / 8.0
    return hot / rate_mb_s + RESUME_S


class Pair:
    """Hourly difference g = I_s - I_d and its running integral G for one ordered region pair."""

    def __init__(self, g):
        self.g = g
        self.H = len(g)
        self.G = np.concatenate([[0.0], np.cumsum(g)])
        self._cummax = {}

    def at(self, x):
        j = np.minimum(np.floor(x).astype(int), self.H - 1)
        return self.G[j] + (x - j) * self.g[j]

    def _cm(self, j0):
        cm = self._cummax.get(j0)
        if cm is None:
            cm = np.maximum.accumulate(self.G[j0 + 1:])
            self._cummax[j0] = cm
        return cm

    def first_crossing(self, a, rise):
        """First time x >= a at which G(x) - G(a) >= rise (rise > 0). inf if never in the window."""
        out = np.full(len(a), np.inf)
        ok = (a < self.H) & np.isfinite(rise)
        if not ok.any():
            return out
        ids = np.nonzero(ok)[0]
        j0_all = np.floor(a[ids]).astype(int)
        order = np.argsort(j0_all, kind="stable")
        ids, j0_all = ids[order], j0_all[order]
        bounds = np.flatnonzero(np.diff(j0_all)) + 1
        for chunk in np.split(np.arange(len(ids)), bounds):
            sel = ids[chunk]
            j0 = j0_all[chunk[0]]
            ga = self.at(a[sel])
            tgt = ga + rise[sel]
            cm = self._cm(j0)
            pos = np.searchsorted(cm, tgt, side="left")
            found = pos < len(cm)
            if not found.any():
                continue
            sel, pos, ga, tgt = sel[found], pos[found], ga[found], tgt[found]
            seg = j0 + pos
            start_t = np.where(pos == 0, a[sel], seg)
            start_g = np.where(pos == 0, ga, self.G[seg])
            out[sel] = start_t + (tgt - start_g) / self.g[seg]
        return out


def build_pairs(ci):
    n = ci.shape[0]
    return {(s, d): Pair(ci[s] - ci[d]) for s in range(n) for d in range(n) if s != d}


# ---------------------------------------------------------------- RQ2 and RQ5

def first_proposals(vms, ci, seed):
    """Home region, decision hour, destination for each VM's first proposed move."""
    n_reg, H = ci.shape
    rng = np.random.default_rng(seed)
    home = rng.integers(0, n_reg, size=len(vms))
    cleanest = ci.argmin(axis=0)
    cleaner = ci.min(axis=0)[None, :] < ci
    nxt = np.full((n_reg, H + 1), H, dtype=int)
    for h in range(H - 1, -1, -1):
        nxt[:, h] = np.where(cleaner[:, h], h, nxt[:, h + 1])
    first_epoch = np.floor(vms["start_h"].to_numpy()).astype(int) + 1
    first_epoch = np.minimum(first_epoch, H)
    t_dec = nxt[home, first_epoch]
    alive = t_dec < vms["end_h"].to_numpy()
    out = pd.DataFrame({
        "home": home, "t_dec": t_dec, "alive_at_decision": alive,
        "dest": np.where(t_dec < H, cleanest[np.minimum(t_dec, H - 1)], -1),
    })
    return out


def summary_row(f):
    rem = f["rem_h"].sum()
    return {
        "proposals": len(f),
        "share_paid_back": (f["status"] == "yes").mean() if len(f) else np.nan,
        "share_not_paid_back": (f["status"] == "no").mean() if len(f) else np.nan,
        "share_undetermined": (f["status"] == "undetermined").mean() if len(f) else np.nan,
        "vmh_share_paid_back": f.loc[f["status"] == "yes", "rem_h"].sum() / rem if rem > 0 else np.nan,
        "median_payback_h": f["payback_h"].median(),
        "baseline_kg": f["baseline"].sum() / 1000,
        "gross_saving_kg": f["s_life"].sum() / 1000,
        "migration_kg": f["c_mig"].sum() / 1000,
        "net_migrate_all_kg": f["net"].sum() / 1000,
        "net_oracle_kg": f["net"].clip(lower=0).sum() / 1000,
    }


def rq2(vms, ci, pairs, seeds, pue):
    rows, cap_rows = [], []
    H = ci.shape[1]
    home_prefix = np.concatenate([np.zeros((ci.shape[0], 1)), np.cumsum(ci, axis=1)], axis=1)
    for seed in seeds:
        prop = first_proposals(vms, ci, seed)
        m = prop["alive_at_decision"].to_numpy()
        n_all = len(vms)
        p = prop[m].reset_index(drop=True)
        v = vms[m].reset_index(drop=True)
        src, dst, t = p["home"].to_numpy(), p["dest"].to_numpy(), p["t_dec"].to_numpy()
        end_h, cens = v["end_h"].to_numpy(), v["censored"].to_numpy()
        mem = v["mem_gb"].to_numpy()
        cat = v["category"].to_numpy()
        critical = cat == CRITICAL_CATEGORY
        ibar = 0.5 * (ci[src, t] + ci[dst, t])
        rem_h = end_h - t
        for basis in POWER_BASES:
            p_kw = vm_kw(v["avg_cpu"].to_numpy(), v["vcpu"].to_numpy(), basis)
            j_end = np.minimum(np.floor(end_h).astype(int), H - 1)
            base_int = (home_prefix[src, j_end] + (end_h - j_end) * ci[src, j_end]) - home_prefix[src, t]
            baseline_g = p_kw * pue * base_int
            for cls, cdef in CLASSES.items():
                for bw in BANDWIDTH_GBPS:
                    v_gb, e_srv, dur = migration(mem, cdef["k"], bw)
                    a = t + dur
                    for e_net in E_NET_KWH_PER_GB:
                        c_mig = (e_srv * pue + e_net * v_gb) * ibar
                        with np.errstate(divide="ignore"):
                            rise = np.where(p_kw > 0, c_mig / (p_kw * pue), np.inf)
                        x = np.full(len(p), np.inf)
                        s_life = np.zeros(len(p))
                        for (s, d), pr in pairs.items():
                            idx = np.nonzero((src == s) & (dst == d))[0]
                            if len(idx) == 0:
                                continue
                            x[idx] = pr.first_crossing(a[idx], rise[idx])
                            live = end_h[idx] > a[idx]
                            li = idx[live]
                            s_life[li] = p_kw[li] * pue * (pr.at(end_h[li]) - pr.at(a[li]))
                        paid = x <= end_h
                        status = np.where(paid, "yes", np.where(cens, "undetermined", "no"))
                        net = s_life - c_mig
                        frame = pd.DataFrame({"mem_gb": mem, "category": cat, "status": status,
                                              "rem_h": rem_h, "c_mig": c_mig, "s_life": s_life,
                                              "net": net, "baseline": baseline_g,
                                              "payback_h": np.where(paid, x - t, np.nan)})
                        key = {"seed": seed, "power_basis": basis, "workload_class": cls,
                               "k": round(cdef["k"], 4), "bandwidth_gbps": bw, "e_net_kwh_per_gb": e_net}
                        groups = ([("all", frame)]
                                  + [(f"memory:{g}", gdf) for g, gdf in frame.groupby("mem_gb")]
                                  + [(f"category:{g}", gdf) for g, gdf in frame.groupby("category")])
                        for label, f in groups:
                            rows.append({**key, "group": label,
                                         "vms_in_split": n_all if label == "all" else np.nan,
                                         **summary_row(f)})
                        if not critical.any():
                            continue
                        total_base = baseline_g.sum()
                        crit_base = baseline_g[critical].sum()
                        for scaling in HOT_SET_SCALING:
                            down = downtime_s(mem, cls, bw, scaling)
                            for cap in DOWNTIME_CAPS_S:
                                blocked = critical & (down > cap)
                                allowed = ~blocked
                                n_crit = int(critical.sum())
                                cap_rows.append({
                                    **key, "hot_set_scaling": scaling, "downtime_cap_s": cap,
                                    "critical_proposals": n_crit,
                                    "share_critical_blocked": blocked.sum() / n_crit if n_crit else np.nan,
                                    "share_blocked_that_paid_back": (paid[blocked].mean() if blocked.any() else np.nan),
                                    "median_critical_downtime_s": float(np.median(down[critical])) if n_crit else np.nan,
                                    "baseline_kg": total_base / 1000,
                                    "critical_baseline_kg": crit_base / 1000,
                                    "net_migrate_all_kg": net[allowed].sum() / 1000,
                                    "net_oracle_kg": np.clip(net[allowed], 0, None).sum() / 1000,
                                    "critical_net_oracle_kg": np.clip(net[allowed & critical], 0, None).sum() / 1000,
                                    "forgone_oracle_kg": np.clip(net[blocked], 0, None).sum() / 1000,
                                })
    return pd.DataFrame(rows), pd.DataFrame(cap_rows)


# ---------------------------------------------------------------- RQ1

def vm_types(vms):
    combo = vms.groupby(["mem_gb", "vcpu"]).agg(n=("avg_cpu", "size"), median_cpu=("avg_cpu", "median")).reset_index()
    combo["share"] = combo["n"] / len(vms)
    return combo[combo["share"] >= RQ1_MIN_TYPE_SHARE].reset_index(drop=True)


def rq1(types, ci, pairs, regions, pue):
    H = ci.shape[1]
    h0 = np.arange(0, H - RQ1_HORIZON_H)
    pay_rows, enet_rows = [], []
    for (s, d), pr in pairs.items():
        hours = h0[ci[d, h0] < ci[s, h0]]
        if len(hours) == 0:
            continue
        ibar = 0.5 * (ci[s, hours] + ci[d, hours])
        for _, ty in types.iterrows():
            for basis in POWER_BASES:
                p_kw = float(vm_kw(ty["median_cpu"], ty["vcpu"], basis))
                for cls, cdef in CLASSES.items():
                    for bw in BANDWIDTH_GBPS:
                        v_gb, e_srv, dur = migration(ty["mem_gb"], cdef["k"], bw)
                        a = hours + dur
                        for e_net in E_NET_KWH_PER_GB:
                            c_mig = (e_srv * pue + e_net * v_gb) * ibar
                            rise = c_mig / (p_kw * pue) if p_kw > 0 else np.full(len(hours), np.inf)
                            x = pr.first_crossing(a, rise)
                            tstar = x - hours
                            tstar[tstar > RQ1_HORIZON_H] = np.inf
                            pay_rows.append({
                                "src": regions[s], "dst": regions[d], "memory_gb": ty["mem_gb"],
                                "vcpu": ty["vcpu"], "avg_cpu": ty["median_cpu"], "power_basis": basis,
                                "workload_class": cls, "k": round(cdef["k"], 4),
                                "bandwidth_gbps": bw, "e_net_kwh_per_gb": e_net,
                                "decision_hours": len(hours),
                                "median_payback_h": float(np.quantile(tstar, 0.5, method="inverted_cdf")),
                                "p90_payback_h": float(np.quantile(tstar, 0.9, method="inverted_cdf")),
                                **{f"share_within_{h}h": float((tstar <= h).mean()) for h in ENET_HORIZONS_H},
                            })
                        if bw == 1.0:
                            for hz in ENET_HORIZONS_H:
                                b = np.minimum(hours + hz, H)
                                saving = p_kw * pue * np.where(b > a, pr.at(b) - pr.at(np.minimum(a, H)), 0.0)
                                e_star = (saving - e_srv * pue * ibar) / (v_gb * ibar)
                                enet_rows.append({
                                    "src": regions[s], "dst": regions[d], "memory_gb": ty["mem_gb"],
                                    "vcpu": ty["vcpu"], "avg_cpu": ty["median_cpu"], "power_basis": basis,
                                    "workload_class": cls, "k": round(cdef["k"], 4),
                                    "horizon_h": hz, "decision_hours": len(hours),
                                    "share_positive": float((e_star > 0).mean()),
                                    "p10_breakeven_kwh_per_gb": float(np.quantile(e_star, 0.1)),
                                    "median_breakeven_kwh_per_gb": float(np.median(e_star)),
                                    "p90_breakeven_kwh_per_gb": float(np.quantile(e_star, 0.9)),
                                })
    return pd.DataFrame(pay_rows), pd.DataFrame(enet_rows)


def downtime_table(mem_sizes):
    rows = []
    for cls, cdef in CLASSES.items():
        for mem in mem_sizes:
            for bw in BANDWIDTH_GBPS:
                for scaling in HOT_SET_SCALING:
                    rows.append({"workload_class": cls, "k": round(cdef["k"], 4),
                                 "hot_mb_per_gb_or_fixed": round(cdef["hot_mb"], 3),
                                 "memory_gb": mem, "bandwidth_gbps": bw, "hot_set_scaling": scaling,
                                 "downtime_s": float(downtime_s(mem, cls, bw, scaling))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Offline carbon payback analysis for Paper C.")
    ap.add_argument("--vmtable", required=True)
    ap.add_argument("--has-header", action="store_true")
    ap.add_argument("--vm-format", choices=["azure", "huawei"], default="azure")
    ap.add_argument("--assumed-cpu", type=float,
                    help="average CPU utilisation in percent for every VM; required for --vm-format huawei")
    ap.add_argument("--carboncast-dir", required=True,
                    help="folder with <REGION>_<basis>_emissions.csv files, flat or one subfolder per region")
    ap.add_argument("--regions", default="PJM,CISO,ERCO,BPAT")
    ap.add_argument("--ci-basis", choices=["lifecycle", "direct"], default="lifecycle")
    ap.add_argument("--ci-start", required=True, help="UTC hour mapped to trace second 0, e.g. 2021-01-04T00:00")
    ap.add_argument("--split", choices=["train", "eval", "full"], default="train")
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
        vms, trace_end_s = load_huawei(args.vmtable, args.split, args.assumed_cpu)
        workload = f"huawei-cpu{args.assumed_cpu:g}"
    else:
        if args.assumed_cpu is not None:
            fail("--assumed-cpu applies to the Huawei trace only; Azure records CPU utilisation")
        vms, trace_end_s = load_vms(args.vmtable, args.has_header, args.split)
        workload = "azure"
    trace_hours = int(np.ceil(trace_end_s / 3600.0))
    ci = load_ci(args.carboncast_dir, regions, args.ci_basis, start, trace_hours)
    pairs = build_pairs(ci)
    os.makedirs(args.out, exist_ok=True)
    label = f"{workload}-{'-'.join(r.lower() for r in regions)}-{args.ci_basis}-{start:%Y%m%d}-{args.split}"

    print(f"Regions: {regions}; carbon basis: {args.ci_basis}; window from {start} UTC; split: {args.split}")
    print("Mean carbon intensity in window (g/kWh): " +
          ", ".join(f"{r} {ci[i].mean():.1f}" for i, r in enumerate(regions)))
    print(f"Workload: {workload}; trace window {trace_hours} h; VMs in split: {len(vms):,}")
    print("Workload classes (Liu et al. 2013): " +
          "; ".join(f"{c} k={d['k']:.3f} hot={d['hot_mb']:.2f} MB" for c, d in CLASSES.items()))

    files = []
    f0 = os.path.join(args.out, f"rq5-downtime-model-{label}.csv")
    downtime_table(sorted(vms["mem_gb"].unique())).to_csv(f0, index=False)
    files.append(f0)

    types = vm_types(vms)
    pay, enet = rq1(types, ci, pairs, regions, args.pue)
    f1 = os.path.join(args.out, f"rq1-payback-{label}.csv")
    f2 = os.path.join(args.out, f"rq1-breakeven-enet-{label}.csv")
    pay.to_csv(f1, index=False)
    enet.to_csv(f2, index=False)
    files += [f1, f2]

    res, cap = rq2(vms, ci, pairs, seeds, args.pue)
    f3 = os.path.join(args.out, f"rq2-proposals-{label}.csv")
    res.to_csv(f3, index=False)
    files.append(f3)
    if len(cap):
        f4 = os.path.join(args.out, f"rq5-downtime-cap-{label}.csv")
        cap.to_csv(f4, index=False)
        files.append(f4)
    else:
        print(f"\nNo {CRITICAL_CATEGORY} VMs in this workload; RQ5 downtime-cap results not written.")

    head = res[res["group"] == "all"].groupby(
        ["power_basis", "workload_class", "bandwidth_gbps", "e_net_kwh_per_gb"]).agg(
        paid=("share_paid_back", "mean"), net_all_kg=("net_migrate_all_kg", "mean"),
        net_oracle_kg=("net_oracle_kg", "mean"), baseline_kg=("baseline_kg", "mean")).reset_index()
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print("\nRQ2, attributed basis, 1 Gbps, mean over seeds:")
        print(head[(head["power_basis"] == "attributed") & (head["bandwidth_gbps"] == 1.0)].round(3).to_string(index=False))
    print("\n" + "\n".join(f"Wrote {f}" for f in files))


if __name__ == "__main__":
    main()
