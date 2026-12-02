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
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'axes.labelweight': 'bold',
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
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
    ("DimeNet++", "dp", ORANGE, "GNN/DimeNetPP",         ("Chromophore_DimeNetPP", "QM9_extend_DimeNetPP", "CSD_DimeNetPP")),
    ("rEGNN",    "rg", GREEN,  "GNN/rEGNN",              ("Chromophore_GNN", "QM9_extend_GNN", "CSD_GNN")),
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
    covers the OCELOT and QM9-extend datasets (already restricted to their splits)
    and the CSD dataset, which is loaded in full but of which only the results.csv
    subset is used.  The total count is the number of atoms in the graph, and the
    aromatic count is the number of atoms incident to an edge whose attr equals
    AROMATIC_CODE, i.e. both come from the stored graphs.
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


def uniform_edges(x, n_bins=None, coarsen=1.0):
    """Uniformly spaced integer bin edges over [x_min, x_max].

    When n_bins is None the width follows the Freedman-Diaconis rule
    (2 * IQR * n^(-1/3)) rounded up to an integer, then multiplied by `coarsen`.
    """
    x = np.asarray(x, float)
    x_min, x_max = int(x.min()), int(x.max())

    if n_bins is None:
        n = x.size
        q75, q25 = np.percentile(x, [75, 25])
        iqr = q75 - q25
        width = 2.0 * iqr * n ** (-1.0 / 3.0) if iqr > 0 else 1.0
        width = max(1.0, np.ceil(width) * coarsen)
        n_bins = max(2, int(np.ceil((x_max + 1 - x_min) / width)))

    edges = np.linspace(x_min, x_max + 1, n_bins + 1)
    edges = sorted(set(int(round(e)) for e in edges))
    if len(edges) < 2:
        edges = [x_min, x_max + 1]
    return edges


REF_KEY = "dp"          # DimeNet++ is the reference the deltas are taken against


def draw(rows, xkey, n_bins, coarsen, title, out_png, target_tag, ylabel_tag,
         cap_frac=1.0):
    """Delta MAE against a uniformly binned atom count.

    xkey selects the variable: 'n_atoms' (total atoms) or 'n_arom_atoms'
    (aromatic-bond atoms).  Bins are uniform over [0, x_max], positions on the axis
    are evenly spaced categories, and every delta is taken against DimeNet++.

    Bins after the peak bin whose capacity falls below cap_frac times the mean bin
    capacity are dropped, so the sparse tail does not produce a run of noisy points.
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.4))

    x_all = np.array([int(r[xkey]) for r in rows], float)
    if x_all.size == 0:
        raise SystemExit("no molecules matched")
    edges = uniform_edges(x_all, n_bins, coarsen=coarsen)
    n_bar = len(edges) - 1
    xlabels = [f"{edges[i]}\u2013{edges[i+1]-1}" if edges[i+1] - 1 > edges[i]
               else f"{edges[i]}" for i in range(n_bar)]

    mae, ns = {}, []
    for i in range(n_bar):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bar - 1:
            sel = [r for r in rows if lo <= int(r[xkey]) <= hi]
        else:
            sel = [r for r in rows if lo <= int(r[xkey]) < hi]
        ns.append(len(sel))
        for m in MODELS:
            v = np.array([float(r[f"e_{m[1]}_{target_tag}"]) for r in sel], float)
            v = v[np.isfinite(v)]
            mae.setdefault(m[1], []).append(v.mean() if len(v) else np.nan)

    # ---- drop low-capacity bins in the tail ----
    # the tail starts after the bin with the largest capacity; within the tail,
    # every bin below the mean capacity (total molecules / number of bins) is
    # dropped, and the curve stops at the last surviving bin
    avg_cap = (sum(ns) / len(ns)) if ns else 0.0
    peak = int(np.argmax(ns)) if ns else 0
    keep = [i for i in range(len(ns))
            if i <= peak or ns[i] >= cap_frac * avg_cap]

    xp = np.arange(len(keep), dtype=float)
    ns = [ns[i] for i in keep]
    xlabels = [xlabels[i] for i in keep]
    for k in mae:
        mae[k] = [mae[k][i] for i in keep]

    margin = 0.5

    for m in MODELS:
        if m[1] == REF_KEY:
            continue
        delta = np.array(mae[m[1]], float) - np.array(mae[REF_KEY], float)
        ax.plot(xp, delta, color=m[2], lw=1.8, marker="o", ms=6,
                label=m[0], zorder=3)

    ax.axhline(0.0, color="#7F8C8D", lw=1.2, ls="--", zorder=1,
               label=MODELS_BY_KEY[REF_KEY][0] + " (reference)")

    dmin, dmax = 0.0, 0.0
    for m in MODELS:
        if m[1] == REF_KEY:
            continue
        d = np.array(mae[m[1]], float) - np.array(mae[REF_KEY], float)
        d = d[np.isfinite(d)]
        if d.size:
            dmin = min(dmin, float(d.min()))
            dmax = max(dmax, float(d.max()))
    pad = 0.20 * max(dmax - dmin, 1e-6)

    ax.set_xlim(xp[0] - margin, xp[-1] + margin)
    ax.set_ylim(dmin - pad, dmax + pad)

    # per-bin capacity labels, inside the axes so they do not widen the y range
    for x, n in zip(xp, ns):
        if n:
            ax.text(x, dmax + pad * 0.55, f"N={n}", ha="center", va="center",
                    fontsize=8, color="#333333", zorder=5)

    ax.set_xticks(xp)
    ax.set_xticklabels(xlabels, fontsize=9)
    ax.set_xlabel(r"Number of atoms")
    ax.set_ylabel(r"$\Delta$MAE of $E_{\rm %s}$ (eV)" % (ylabel_tag))
    ax.set_title(title, fontsize=13, fontweight="bold", color="#34495E", pad=10)
    ax.grid(True, linestyle="--", alpha=0.3, color="#BDC3C7", zorder=0)
    sns.despine(ax=ax, top=True, right=True)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9, markerscale=1.5, handletextpad=0.2)
    fig.tight_layout(pad=1.0)
    fig.savefig(out_png)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ocelot", choices=["ocelot", "qm9-extend", "csd"])
    ap.add_argument("--target", default="s1",
                    help="one or more targets, comma separated: " + ",".join(TARGETS_ALL))
    ap.add_argument("--xkey", default="n_atoms", choices=["n_atoms", "n_arom_atoms"],
                    help="variable on the x axis (default: total atom count)")
    ap.add_argument("--n-bins", type=int, default=None,
                    help="number of uniform bins (default: Freedman-Diaconis)")
    ap.add_argument("--coarsen", type=float, default=1.0,
                    help=">1 widens the adaptive bins")
    ap.add_argument("--cap-frac", type=float, default=1.0,
                    help="bins after the peak whose capacity is below this fraction "
                         "of the mean bin capacity are dropped")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--seed", default="0")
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

    # molecule ids come from the first column of results.csv; the atom counts are
    # then taken only for those molecules
    splits = [s.strip() for s in args.splits.split(",")]
    ids = []
    for split in splits:
        ids.extend(load_results(MODELS[0][1], args.dataset, args.seed, split,
                                args.inference_root).keys())
    meta = atom_counts_table(args.dataset, args.dataset_root, sorted(set(ids)))

    rows = []
    for split in splits:
        rows.extend(collect(args.dataset, split, args.seed, args.inference_root,
                            args.dataset_root, targets, meta))
    print(f"molecules: {len(rows)} | {args.xkey} range: "
          f"{min(int(r[args.xkey]) for r in rows)}-{max(int(r[args.xkey]) for r in rows)}")

    for tag in tags:
        draw(rows, args.xkey, args.n_bins, args.coarsen, '',
             f"{args.out_dir}/arom_err_{args.dataset}_{args.xkey}_{tag}.png",
             tag, TARGETS_ALL[tag][1], cap_frac=args.cap_frac)


if __name__ == "__main__":
    main()