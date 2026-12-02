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


def arom_atoms_table(dataset, dataset_root, ids):
    """Aromatic-bond atom count for exactly the molecules listed in results.csv.

    `ids` are the normalised ids from the first column of results.csv; entries are
    located by matching the dataset's molecule names against them, so the same code
    covers the OCELOT and QM9-extend datasets (already restricted to their splits)
    and the CSD dataset, which is loaded in full but of which only the results.csv
    subset is used.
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
        ea = d.edge_attr
        if ea is None:
            table[name] = 0
            continue
        ea = ea.reshape(-1)
        if ea.dtype.is_floating_point:
            ea = ea.long()
        ei = d.edge_index
        atoms = set()
        for e in (ea == AROMATIC_CODE).nonzero(as_tuple=True)[0].tolist():
            atoms.add(int(ei[0, e])); atoms.add(int(ei[1, e]))
        table[name] = len(atoms)

    missing = sorted(wanted - set(table))
    if missing:
        raise SystemExit(f"{len(missing)} ids from results.csv were not found in the "
                         f"{dataset} dataset, e.g. {missing[:5]}")
    return table


def collect(dataset, split, seed, inference_root, dataset_root, targets, arom):
    """Rows for one split: aromatic-atom count plus |error| per model per target."""
    per_model = {m[1]: load_results(m[1], dataset, seed, split, inference_root)
                 for m in MODELS}
    ids = set(per_model[MODELS[0][1]])
    for k in per_model:
        ids &= set(per_model[k])
    rows = []
    for name in sorted(ids & set(arom)):
        rec = {"name": name, "n_arom_atoms": arom[name]}
        for m in MODELS:
            pred, true = per_model[m[1]][name]
            for tag, (idx, _) in targets.items():
                rec[f"e_{m[1]}_{tag}"] = abs(pred[idx] - true[idx])
        rows.append(rec)
    return rows


def draw(rows, bins, xpos, xticks, xlabels, title, out_png, target_tag, ylabel_tag):
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    means, sems, ns = {}, {}, []
    for lo, hi in bins:
        sel = [r for r in rows if lo <= int(r["n_arom_atoms"]) < hi]
        ns.append(len(sel))
        for m in MODELS:
            v = np.array([float(r[f"e_{m[1]}_{target_tag}"]) for r in sel], float)
            v = v[np.isfinite(v)]
            means.setdefault(m[1], []).append(v.mean() if len(v) else np.nan)
            sems.setdefault(m[1], []).append(
                v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)

    w = 0.27
    xp = np.array(xpos, float)
    for m, off in zip(MODELS, [-w, 0.0, w]):
        ax.bar(xp + off, means[m[1]], width=w, yerr=sems[m[1]], color=m[2], alpha=0.9,
               capsize=2, error_kw=dict(lw=0.8, ecolor="#333333"), label=m[0])

    finite = [v for k in means for v in means[k] if np.isfinite(v)]
    gap = 0.04 * (max(finite) if finite else 1.0)
    label_ys = []
    for i, (x, n) in enumerate(zip(xp, ns)):
        tops = [means[k][i] + sems[k][i] for k in means if np.isfinite(means[k][i])]
        if n and tops:
            ly = max(tops) + gap
            label_ys.append(ly)
            ax.text(x, ly, f"N={n}", ha="center", va="bottom", fontsize=9, color="#333333")
    if label_ys:
        ax.set_ylim(top=max(label_ys) * 1.15)

    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels)
    ax.set_xlabel(r"Atoms in aromatic bonds ($n_{arom}$)")
    ax.set_ylabel(r"MAE of $E_{\rm %s}$ (eV)" % ylabel_tag)
    ax.set_title(title, fontsize=14, fontweight="bold", color="#34495E", pad=10)
    ax.grid(True, linestyle="--", alpha=0.3, color="#BDC3C7", zorder=0)
    sns.despine(ax=ax, top=True, right=True)
    ax.legend(loc="upper right", fontsize=12, framealpha=0.9, markerscale=1.5, handletextpad=0.2)
    fig.tight_layout(pad=1.0)
    fig.savefig(out_png)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ocelot", choices=["ocelot", "qm9-extend", "csd"])
    ap.add_argument("--target", default="s1",
                    help="one or more targets, comma separated: " + ",".join(TARGETS_ALL))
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

    # molecule ids come from the first column of results.csv; aromatic-atom counts
    # are then taken only for those molecules
    splits = [s.strip() for s in args.splits.split(",")]
    ids = []
    for split in splits:
        ids.extend(load_results(MODELS[0][1], args.dataset, args.seed, split,
                                args.inference_root).keys())
    arom = arom_atoms_table(args.dataset, args.dataset_root, sorted(set(ids)))

    rows = []
    for split in splits:
        rows.extend(collect(args.dataset, split, args.seed, args.inference_root,
                            args.dataset_root, targets, arom))
    print(f"molecules: {len(rows)} | n_arom_atoms range: "
          f"{min(int(r['n_arom_atoms']) for r in rows)}-{max(int(r['n_arom_atoms']) for r in rows)}")

    if args.dataset == "qm9-extend":
        edges = [0, 1, 2, 3, 4, 5, 6, 7, 10]
        n_bar = len(edges) - 1
        bins = [(edges[i], edges[i + 1]) for i in range(n_bar)]
        xpos, xticks = list(range(n_bar)), list(range(n_bar))
        xlabels = ["0", "1", "2", "3", "4" ,"5", "6", "7-9"]
    elif args.dataset == 'ocelot':
        edges = [0, 1,5,11, 17, 23, 29, 63]#37, 43, 49, 55, 63]
        n_bar = len(edges) - 1
        bins = [(edges[i], edges[i + 1]) for i in range(n_bar)]
        xpos, xticks = list(range(n_bar)), list(range(n_bar))
        # xlabels = ["0", "1", "2", "3", "4" ,"5", "6", "7-9"]
        xlabels = [f"{edges[i]}\u2013{edges[i+1]-1}" for i in range(n_bar)]
    elif args.dataset == 'csd':
        edges = [0,  1,5, 11, 17, 23, 29, 151]#37, 43, 49, 55, 63, 157]
        n_bar = len(edges) - 1
        bins = [(edges[i], edges[i + 1]) for i in range(n_bar)]
        xpos, xticks = list(range(n_bar)), list(range(n_bar))
        xlabels = [f"{edges[i]}\u2013{edges[i+1]-1}" for i in range(n_bar)]

    for tag in tags:
        draw(rows, bins, xpos, xticks, xlabels, '',
             f"{args.out_dir}/arom_{args.dataset}_{tag}.png", tag, TARGETS_ALL[tag][1])


if __name__ == "__main__":
    main()