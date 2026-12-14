"""Paper v3, run R6: account-level test PR-AUC and transfer-level E1 restricted to test days before a cut.

usage: paper_v3_r6_account_level_prauc_and_e1_before_test_cut.py --scores <export.csv.gz> [...] --out-dir <dir>
       [--test-cut 2022-09-11]

Per MEGA score export (one per seed), on the TEST split only (nothing is fitted here):
  1. Account PR-AUC. account_view() of the test window: M(v) = highest M among v's scored test transfers
     (0 if none scored), y(v) = 1 if v is party to any laundering test transfer. PR-AUC two ways:
     sklearn average_precision_score, and auc(recall, precision) from precision_recall_curve (the rule MEGA's
     own logs and our export self-check use). Proposal target O3: node PR-AUC >= 0.70.
  2. E1 before the cut. Scored test transfers with timestamp < cut: minority-class F1 at M > 0.5 and PR-AUC as
     auc(recall, precision), exactly as export_mega_pna_edge_scores_from_checkpoint.py computes them. The same
     numbers on the full test split are reported next to them as a check against the export self-check.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, f1_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import identifier_sweep_library as lib  # noqa: E402


def pr_auc_trapezoid(y: np.ndarray, s: np.ndarray) -> float:
    prec, rec, _ = precision_recall_curve(y, s)
    return float(auc(rec, prec))


def transfer_metrics(t: pd.DataFrame) -> dict:
    t = t[t["M"].notna()]
    y, m = t["y"].to_numpy(), t["M"].to_numpy()
    return {"transfers_scored": int(len(t)), "laundering_scored": int(y.sum()),
            "f1_at_0.5": round(float(f1_score(y, m > 0.5)), 4), "pr_auc": round(pr_auc_trapezoid(y, m), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--test-cut", default="2022-09-11")
    a = ap.parse_args()

    per_seed = {}
    for f in a.scores:
        tx = lib.load_edge_scores(f)
        win = lib.split_windows(tx, a.test_cut)
        test = lib.window_transfers(tx, win["test"])
        before = lib.window_transfers(tx, win["test_before_cut"])
        view = lib.account_view(test)
        y, m = view["y"].to_numpy(), view["M"].to_numpy()
        per_seed[f.name] = {
            "account_level_test": {
                "accounts": int(len(view)), "accounts_scored": int(view["scored"].sum()),
                "laundering_accounts": int(y.sum()),
                "pr_auc_average_precision": round(float(average_precision_score(y, m)), 4),
                "pr_auc_trapezoid_auc_recall_precision": round(pr_auc_trapezoid(y, m), 4)},
            "e1_full_test": transfer_metrics(test),
            "e1_test_before_cut": transfer_metrics(before),
        }
        print(f.name, json.dumps(per_seed[f.name]), flush=True)

    def ms(path: list[str]) -> dict:
        v = []
        for r in per_seed.values():
            x = r
            for k in path:
                x = x[k]
            v.append(x)
        return {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None}

    summary = {
        "account_pr_auc_average_precision": ms(["account_level_test", "pr_auc_average_precision"]),
        "account_pr_auc_trapezoid": ms(["account_level_test", "pr_auc_trapezoid_auc_recall_precision"]),
        "e1_full_test_f1": ms(["e1_full_test", "f1_at_0.5"]),
        "e1_full_test_pr_auc": ms(["e1_full_test", "pr_auc"]),
        "e1_before_cut_f1": ms(["e1_test_before_cut", "f1_at_0.5"]),
        "e1_before_cut_pr_auc": ms(["e1_test_before_cut", "pr_auc"]),
    }
    o3 = {k: ("pass" if summary[k]["mean"] >= 0.70 else "fail")
          for k in ("account_pr_auc_average_precision", "account_pr_auc_trapezoid")}
    out = {"test_cut": a.test_cut, "scores": [str(p) for p in a.scores], "per_seed": per_seed,
           "mean_sd_over_seeds": summary, "target_O3_node_pr_auc_ge_0.70": o3}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "results.json").write_text(json.dumps(out, indent=1))

    pct = lambda d: f"{100 * d['mean']:.2f} ± {100 * d['sd']:.2f}" if d["sd"] is not None else f"{100 * d['mean']:.2f}"
    first = next(iter(per_seed.values()))
    lines = [
        "# R6: account-level PR-AUC and E1 before the test cut (HI-Small, MEGA-PNA)", "",
        f"Seeds: {len(per_seed)} score exports (best-validation checkpoints). Test split only; nothing fitted. "
        "Mean ± sd over seeds, in %.", "",
        "## Account-level test PR-AUC (proposal target O3: ≥ 0.70)", "",
        "| Computation | PR-AUC | O3 |", "| --- | --- | --- |",
        f"| sklearn average_precision_score | {pct(summary['account_pr_auc_average_precision'])} | "
        f"{o3['account_pr_auc_average_precision']} |",
        f"| auc(recall, precision) (MEGA's rule) | {pct(summary['account_pr_auc_trapezoid'])} | "
        f"{o3['account_pr_auc_trapezoid']} |", "",
        f"Accounts active in the test window: {first['account_level_test']['accounts']:,} "
        f"(scored {first['account_level_test']['accounts_scored']:,}), of which laundering "
        f"{first['account_level_test']['laundering_accounts']:,} (seed 0; identical across seeds unless the sampler differs).", "",
        f"## E1 on test transfers before {a.test_cut} (minority-class F1 at M > 0.5, PR-AUC)", "",
        "| Test transfers | F1 | PR-AUC | Transfers kept (scored) | Laundering kept |", "| --- | --- | --- | --- | --- |",
        f"| All test days (check vs export self-check) | {pct(summary['e1_full_test_f1'])} | "
        f"{pct(summary['e1_full_test_pr_auc'])} | {first['e1_full_test']['transfers_scored']:,} | "
        f"{first['e1_full_test']['laundering_scored']:,} |",
        f"| Before {a.test_cut} | {pct(summary['e1_before_cut_f1'])} | {pct(summary['e1_before_cut_pr_auc'])} | "
        f"{first['e1_test_before_cut']['transfers_scored']:,} | {first['e1_test_before_cut']['laundering_scored']:,} |", "",
        "## Per seed", "", "| Export | account PR-AUC (AP / trapezoid) | E1 all test F1 / PR-AUC | E1 before cut F1 / PR-AUC |",
        "| --- | --- | --- | --- |"]
    for k, r in per_seed.items():
        acc, ft, bc = r["account_level_test"], r["e1_full_test"], r["e1_test_before_cut"]
        lines.append(f"| {k} | {acc['pr_auc_average_precision']:.4f} / {acc['pr_auc_trapezoid_auc_recall_precision']:.4f} | "
                     f"{ft['f1_at_0.5']:.4f} / {ft['pr_auc']:.4f} | {bc['f1_at_0.5']:.4f} / {bc['pr_auc']:.4f} |")
    (a.out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
