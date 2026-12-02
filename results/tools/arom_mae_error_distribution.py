import sys
import csv
import argparse
import numpy as np

sys.path.insert(0, "/home/jingheng/projects/gps_test")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- style replication from addon/utility/pred_vs_true_v2.py ----
try:
    import seaborn as sns
    sns.set_theme(style="ticks", context="paper")
except ImportError:
    pass
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'font.size': 12,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'axes.labelweight': 'bold',
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 12,
    'legend.frameon': True,
    'legend.edgecolor': 'white',
    'axes.linewidth': 1.0,
    'axes.edgecolor': '#333333',
    'xtick.color': '#333333',
    'ytick.color': '#333333',
    'text.color': '#333333',
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

BLUE = "#5B9BD5"; ORANGE = "#ED7D31"; GREEN = "#70AD47"

# display name, model key, colour, framework directory, run-directory suffix
# (ocelot, qm9, csd)
MODELS = [
    ("DimeNet++", "dp", GREEN, "GNN/DimeNetPP",         ("Chromophore_DimeNetPP", "QM9_extend_DimeNetPP", "CSD_DimeNetPP")),
    ("rEGNN",    "rg", ORANGE,  "GNN/rEGNN",              ("Chromophore_GNN", "QM9_extend_GNN", "CSD_GNN")),
    ("rEGNN-GT", "gt", BLUE,   "GPS/rEGNN+Transformer", ("Chromophore_GPS", "QM9_extend_GPS", "CSD_GPS")),
]
MODELS_BY_KEY = {m[1]: m for m in MODELS}

# target key -> (column index in results.csv, y-axis tag)
TARGETS_ALL = {
    "homo":   (0, r"HOMO"),
    "lumo":   (1, r"LUMO"),
    "gs_tot": (2, r"GS, tot"),
    "s1_tot": (3, r"S_1, tot"),
    "t1_tot": (4, r"T_1, tot"),
    "s1":     (5, r"S_1"),
    "t1":     (6, r"T_1"),
}

AROMATIC_CODE = 3


def norm_id(n):
    try:
        return str(int(str(n).strip()))
    except (ValueError, TypeError):
        return str(n).strip()


def load_results(model_key, dataset, seed, split, inference_root):
    """One model/split results.csv: col0 = id, cols1-7 = predictions, last seven
    columns = ground truth (convention of addon/utility/pred_vs_true_v2.py)."""
    frame_dict = {'ocelot': 0, 'qm9-extend': 1, 'csd': 2}
    frame = frame_dict[dataset]
    m = MODELS_BY_KEY[model_key]
    path = (f"{inference_root}/{m[3]}/{m[4][frame]}/{seed}/{split}/results.csv")
    out = {}
    with open(path) as fh:
        for row in csv.reader(fh):
            if not row:
                continue
            out[norm_id(row[0])] = ([float(v) for v in row[1:8]],
                                    [float(v) for v in row[-7:]])
    return out


def atom_counts_table(dataset, dataset_root, ids):
    """Total atom count and aromatic-bond atom count for exactly the molecules
    listed in results.csv.

    `ids` are the normalised ids from the first column of results.csv; entries are
    located by matching the dataset's molecule names against them, so the same code
    covers the OCELOT and QM9-extend datasets (which are already restricted to their
    splits) and the CSD dataset, which is loaded in full but of which only the
    results.csv subset is used.  The total count is the number of atoms in the graph
    and the aromatic count is the number of atoms incident to an edge whose attr
    equals AROMATIC_CODE, i.e. both come from the stored graphs.
    """
    wanted = set(ids)

    if dataset == "ocelot":
        from addon.loader.chromophore import Chromophore
        ds = Chromophore(root=f"{dataset_root}/Chromophore")
    elif dataset == "qm9-extend":
        from addon.loader.qm9_extend import QM9_extend
        ds = QM9_extend(root=f"{dataset_root}/QM9_extend")
    else:
        from addon.loader.csd import CSD
        ds = CSD(root=f"{dataset_root}/CSD", subset='chonf')

    table = {}
    for i in range(len(ds)):
        name = norm_id(ds.get(i).name)
        if name not in wanted:
            continue          # subset filter: only molecules named in results.csv
        d = ds.get(i)
        n_atoms = int(d.x.shape[0])
        ea = d.edge_attr
        if ea is None:
            table[name] = {"n_atoms": n_atoms, "n_arom_atoms": 0}
            continue
        ea = ea.reshape(-1)
        if ea.dtype.is_floating_point:
            ea = ea.long()
        ei = d.edge_index
        atoms = set()
        for e in (ea == AROMATIC_CODE).nonzero(as_tuple=True)[0].tolist():
            atoms.add(int(ei[0, e])); atoms.add(int(ei[1, e]))
        table[name] = {"n_atoms": n_atoms, "n_arom_atoms": len(atoms)}

    missing = sorted(wanted - set(table))
    if missing:
        raise SystemExit(f"{len(missing)} ids from results.csv were not found in the "
                         f"{dataset} dataset, e.g. {missing[:5]}")
    return table


def collect(dataset, split, seed, inference_root, dataset_root, targets, meta):
    """Rows for one split: atom counts plus |error| per model per target."""
    per_model = {m[1]: load_results(m[1], dataset, seed, split, inference_root)
                 for m in MODELS}
    ids = set(per_model[MODELS[0][1]])
    for k in per_model:
        ids &= set(per_model[k])
    rows = []
    for name in sorted(ids & set(meta)):
        rec = {"name": name, **meta[name]}
        for m in MODELS:
            pred, true = per_model[m[1]][name]
            for tag, (idx, _) in targets.items():
                rec[f"e_{m[1]}_{tag}"] = abs(pred[idx] - true[idx])
        rows.append(rec)
    return rows


REF_KEY = "dp"          # DimeNet++ is the reference the deltas are taken against


def draw(rows_by_seed, bins, xlabels, title, out_png, target_tag, ylabel_tag,
         min_n=0):
    """Delta MAE against binned n_arom, with the definition

        delta MAE = MAE(model) - MAE(DimeNet++),

    so a positive value means the model is worse than DimeNet++ and a negative
    value means it is better.

    For every seed the bin means are formed from the paired per-molecule difference
    d_i = |err_model,i| - |err_ref,i| within the same split, then averaged over the
    seeds.  The error bars are the standard deviation of those per-seed bin means
    (how much a single random split moves the result) and are drawn in the colour of
    their own model.  The dotted line is a linear fit weighted by the inverse
    variance of the bin means, 1/SEM^2 with SEM = SD/sqrt(n_seeds), restricted to
    bins whose capacity reaches min_n; its slope and slope error are printed to the
    terminal together with the mean aromatic-bond and total atom counts per bin.
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    seeds = sorted(rows_by_seed)
    multi = len(seeds) > 1

    # horizontal position of each bin and the bin statistics: inside-bin means,
    # averaged over seeds, so curves, fit and tick labels refer to the same quantity
    xc, xar, xa, cap = [], [], [], []
    for lo, hi in bins:
        per_seed_r, per_seed_a, counts = [], [], []
        for s in seeds:
            sel = [r for r in rows_by_seed[s] if lo <= int(r["n_arom_atoms"]) < hi]
            if sel:
                per_seed_r.append(np.mean([int(r["n_arom_atoms"]) for r in sel]))
                per_seed_a.append(np.mean([int(r["n_atoms"]) for r in sel]))
                counts.append(len(sel))
        xar.append(float(np.mean(per_seed_r)) if per_seed_r else np.nan)
        xa.append(float(np.mean(per_seed_a)) if per_seed_a else np.nan)
        xc.append(xar[-1])
        cap.append(int(np.mean(counts)) if counts else 0)
    xc = np.array(xc, float)
    xar = np.array(xar, float)
    xa = np.array(xa, float)
    cap = np.array(cap, float)

    slopes = {}
    curve_mean = {}
    for m in MODELS:
        if m[1] == REF_KEY:
            continue

        # per-seed bin means of the paired difference (model - reference)
        per_seed_curve = []
        for s in seeds:
            rows = rows_by_seed[s]
            vals = []
            for lo, hi in bins:
                sel = [r for r in rows if lo <= int(r["n_arom_atoms"]) < hi]
                if sel:
                    d = np.array([float(r[f"e_{m[1]}_{target_tag}"])
                                  - float(r[f"e_{REF_KEY}_{target_tag}"]) for r in sel], float)
                    d = d[np.isfinite(d)]
                    vals.append(d.mean() if d.size else np.nan)
                else:
                    vals.append(np.nan)
            per_seed_curve.append(vals)
        per_seed_curve = np.array(per_seed_curve, float)
        mean = np.nanmean(per_seed_curve, axis=0)
        curve_mean[m[1]] = mean 
        if multi:
            sd = np.nanstd(per_seed_curve, axis=0, ddof=1)      # spread over splits
            sem = sd / np.sqrt(per_seed_curve.shape[0])          # uncertainty of mean
        else:
            sd = np.zeros_like(mean)
            sem = np.ones_like(mean)

        # line for each seed
        # if multi:
            # for i in range(per_seed_curve.shape[0]):
                # ax.plot(xc, per_seed_curve[i], color=m[2], lw=1.0, alpha=0.22, zorder=2)
        ax.errorbar(xc, mean, yerr=(sd if multi else None), color=m[2], lw=1.8,
                    marker="o", ms=6, capsize=3, elinewidth=1.2, ecolor=m[2],
                    alpha=0.95, label=m[0], zorder=3)

        ok = np.isfinite(mean) & np.isfinite(sem) & (cap >= max(min_n, 1))
        if ok.sum() >= 3:
            # weighted least squares: weights are the inverse variances of the bin
            # means, i.e. 1/SEM^2 (Gauss-Markov); SEM is the standard error of the
            # cross-seed mean, not the standard error of individual molecules
            if multi:
                w = 1.0 / np.maximum(sem[ok], 1e-12) ** 2
            else:
                w = np.ones(int(ok.sum()))
            # slope, intercept = np.polyfit(xc[ok], mean[ok], 1)#, w=w)
            # xw = np.sum(w * xc[ok]) / np.sum(w)
            # den = np.sum(w * (xc[ok] - xw) ** 2)
            # slope_sem = float(np.sqrt(1.0 / den)) if den > 0 else np.nan
            # gx = np.linspace(xc[ok].min(), xc[ok].max(), 100)
            # ax.plot(gx, slope * gx + intercept, color=m[2], lw=1.3, ls=":",
            #         zorder=4, label=f"{m[0]} fit (slope={slope:+.4f})")
            # slopes[m[1]] = (slope, slope_sem)

    ax.axhline(0.0, color="#7F8C8D", lw=1.2, ls="--", zorder=1,
               label=f"{MODELS_BY_KEY[REF_KEY][0]} (reference)")

    # y range from the binned curves and their error bars
    lo_v, hi_v = 0.0, 0.0
    for m in MODELS:
        if m[1] == REF_KEY:
            continue
        for i in range(len(bins)):
            per_seed = []
            for s in seeds:
                d = [float(r[f"e_{m[1]}_{target_tag}"]) - float(r[f"e_{REF_KEY}_{target_tag}"])
                     for r in rows_by_seed[s]
                     if bins[i][0] <= int(r["n_arom_atoms"]) < bins[i][1]]
                d = [x for x in d if np.isfinite(x)]
                if d:
                    per_seed.append(np.mean(d))
            if per_seed:
                lo_v = min(lo_v, min(per_seed))
                hi_v = max(hi_v, max(per_seed))
    pad = 0.20 * max(hi_v - lo_v, 1e-6)

    x_lo, x_hi = float(np.nanmin(xc)), float(np.nanmax(xc))
    span = max(x_hi - x_lo, 1.0)
    ax.set_xlim(x_lo - 0.03 * span, x_hi + 0.03 * span)
    ax.set_ylim(lo_v - 0.8*pad, hi_v + 1.8 * pad)

    ax.set_xticks(xc)
    ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_xlabel(r"Atoms in aromatic bonds ($n_{arom}$)")
    ax.set_ylabel(r"$\Delta$MAE of $E_{\rm %s}$ (eV)" % (ylabel_tag))
    ax.set_title(title, fontsize=14, fontweight="bold", color="#34495E", pad=10)
    ax.grid(True, linestyle="--", alpha=0.3, color="#BDC3C7", zorder=0)
    sns.despine(ax=ax, top=True, right=True)
    ax.legend(loc="upper right", fontsize=12, framealpha=0.6, markerscale=1.5, handletextpad=0.2)
    fig.tight_layout(pad=1.0)
    fig.savefig(out_png)
    plt.close(fig)

    for k, (slope, slope_sem) in slopes.items():
        flag = "" if abs(slope) >= 2 * slope_sem else "   (not distinguishable from 0)"
        print(f"{MODELS_BY_KEY[k][0]:12s} slope = {slope:+.6f} +- {slope_sem:.6f} eV/atom "
              f"({slope * 10:+.4f} +- {slope_sem * 10:.4f} eV/10 atoms){flag}")

      # bin composition and the delta MAE of every model in that bin
    cmp_keys = [m[1] for m in MODELS if m[1] != REF_KEY]
    header = (f"\n{'bin':>9s} {'N/seed':>8s} {'mean n_arom':>12s} {'mean n_atoms':>13s}"
              + "".join(f"{('dMAE ' + MODELS_BY_KEY[k][0]):>20s}" for k in cmp_keys))
    print(header)
    for i, lab in enumerate(xlabels):
        row = f"{lab:>9s} {int(cap[i]):8d} {xar[i]:12.1f} {xa[i]:13.1f}"
        for k in cmp_keys:
            v = curve_mean.get(k, np.full(len(xlabels), np.nan))[i]
            row += f"{v:>+20.4f}" if np.isfinite(v) else f"{'-':>20s}"
        print(row)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="csd", choices=["ocelot", "qm9-extend", "csd"])
    ap.add_argument("--target", default="s1",
                    help="one or more targets, comma separated: " + ",".join(TARGETS_ALL))
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--seeds", default="0,1,2,3,4",
                    help="one or more seeds, comma separated (e.g. 0 or 0,1,2,3,4)")
    ap.add_argument("--min-n", type=int, default=0,
                    help="only bins with at least this capacity enter the linear fit")
    ap.add_argument("--inference-root",
                    default="/home/jingheng/projects/gps_test/run_work/inference")
    ap.add_argument("--dataset-root", default="/home/jingheng/projects/gps_test/datasets")
    ap.add_argument("--out-dir", default="/home/jingheng/projects/gps_test/run_work/graph")
    args = ap.parse_args()

    tags = [t.strip().lower() for t in args.target.split(",")]
    for tag in tags:
        if tag not in TARGETS_ALL:
            raise SystemExit(f"unknown target '{tag}'; choose from {','.join(TARGETS_ALL)}")
    targets = {tag: TARGETS_ALL[tag] for tag in tags}

    seeds = [s.strip() for s in args.seeds.split(",")]

    # molecule ids come from the first column of results.csv; the atom counts are
    # then taken only for those molecules.  Ids are collected across all seeds so
    # that every seed is looked up against the same molecule table.
    splits = [s.strip() for s in args.splits.split(",")]
    ids = []
    for seed in seeds:
        for split in splits:
            ids.extend(load_results(MODELS[0][1], args.dataset, seed, split,
                                    args.inference_root).keys())
    meta = atom_counts_table(args.dataset, args.dataset_root, sorted(set(ids)))

    rows_by_seed = {}
    for seed in seeds:
        rows = []
        for split in splits:
            rows.extend(collect(args.dataset, split, seed, args.inference_root,
                                args.dataset_root, targets, meta))
        rows_by_seed[seed] = rows
        print(f"seed {seed}: molecules {len(rows)} | n_arom_atoms "
              f"{min(int(r['n_arom_atoms']) for r in rows)}-"
              f"{max(int(r['n_arom_atoms']) for r in rows)} | n_atoms "
              f"{min(int(r['n_atoms']) for r in rows)}-"
              f"{max(int(r['n_atoms']) for r in rows)}")

    if args.dataset == "qm9-extend":
        edges = [0, 1, 2, 3, 4, 5, 6, 7, 10]
        xlabels = ["0", "1", "2", "3", "4", "5", "6", "7-9"]
    elif args.dataset == 'ocelot':
        edges = [0, 5, 11, 17, 23, 29, 65]
        xlabels = [f"{edges[i]}\u2013{edges[i+1]-1}" for i in range(len(edges) - 1)]
    else:
        edges = [0, 5, 11, 17, 23, 29, 151]
        xlabels = [f"{edges[i]}\u2013{edges[i+1]-1}" for i in range(len(edges) - 1)]
    bins = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    suffix = "" if len(seeds) == 1 else f"_seeds{seeds[0]}-{seeds[-1]}"
    for tag in tags:
        draw(rows_by_seed, bins, xlabels, '',
             f"{args.out_dir}/arom_dmae_{args.dataset}{suffix}_{tag}.png",
             tag, TARGETS_ALL[tag][1], min_n=args.min_n)


if __name__ == "__main__":
    main()