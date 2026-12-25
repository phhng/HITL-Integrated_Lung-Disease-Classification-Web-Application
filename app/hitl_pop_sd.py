"""Recompute HITL SDs as population SD (ddof=0) from per-seed results."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("app/output/hitl_experiment")
def pop_std(values):
    return float(np.std(np.asarray(values, dtype=float)))

for runs_path in sorted(ROOT.glob("*/hitl_runs_*.csv")):
    tag = runs_path.name.removeprefix("hitl_runs_")
    folder = runs_path.parent
    runs = pd.read_csv(runs_path)

    keys = ["label_noise", "arm", "iteration"]
    summary = pd.read_csv(folder / f"hitl_summary_{tag}")
    for col in [c for c in summary.columns if c.endswith("_std")]:
        metric = col.removesuffix("_std")
        for i, row in summary.iterrows():
            v = runs.loc[(runs[keys] == row[keys]).all(axis=1), metric]
            assert len(v) == row["seeds"], "seed count mismatch"
            assert np.isclose(v.mean(), row[f"{metric}_mean"], atol=2e-4), (metric, i)
            summary.loc[i, col] = round(pop_std(v), 4)
    summary.to_csv(folder / f"hitl_summary_popsd_{tag}", index=False)

    paired = pd.read_csv(folder / f"hitl_paired_vs_controls_{tag}")
    for i, row in paired.iterrows():
        sel = runs[(runs.label_noise == row.label_noise) & (runs.iteration == row.iteration)]
        wide = sel.pivot(index="seed", columns="arm", values=row.metric)
        first, other = row.comparison.split(" - ")
        diff = wide[first] - wide[other]
        assert np.isclose(diff.mean(), row.mean_diff, atol=2e-4), i
        paired.loc[i, "std_diff"] = round(pop_std(diff), 4)
    paired.to_csv(folder / f"hitl_paired_vs_controls_popsd_{tag}", index=False)

    start = pd.read_csv(folder / f"hitl_start_checkpoints_{tag}")
    print(f"\n{folder.name}: round 0, n={len(start)}")
    for m in ["test_acc", "test_f1"]:
        print(f"  {m}: {start[m].mean():.4f} +/- {start[m].std(ddof=0):.4f}")
    last = summary[summary.iteration == summary.iteration.max()]
    print(last[["label_noise", "arm", "acc_after_mean", "acc_after_std",
                "f1_after_mean", "f1_after_std"]].to_string(index=False))