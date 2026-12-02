"""Why did a validation molecule miss? One row per molecule, plus a summary."""

import numpy as np
import pandas as pd

from .pipeline import direct_score, score


def diagnose(ctx, truth, cfg):
    lib = ctx["lib"]
    rows = []
    for mol in ctx["order"]:
        f = ctx["feats"][mol]
        true_key = truth.get(mol)
        keys = lib.ik14[f["idx"]]
        hit = np.flatnonzero(keys == true_key)
        s = score(f, ctx, cfg)
        r = {"molecule_id": mol, "true_ik14": true_key, "n_candidates": len(keys),
             "in_candidates": bool(len(hit)), "rank": 0, "true_has_spec": False,
             "true_direct": np.nan, "true_analog": np.nan, "best_direct": float(direct_score(f, cfg).max(initial=0)),
             "top_score": float(s.max(initial=0))}
        if len(hit):
            j = hit[0]
            r["rank"] = int((s > s[j]).sum()) + 1
            r["true_has_spec"] = bool(f["has_spec"][j])
            r["true_direct"] = float(direct_score(f, cfg)[j])
            r["true_analog"] = float(f["analog"][j])
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(d, k=25):
    n = len(d)
    if n == 0:
        return "no molecules"
    miss_pool = (~d["in_candidates"]).sum()
    in_pool = d["in_candidates"]
    beyond = (in_pool & (d["rank"] > k)).sum()
    top1 = (d["rank"] == 1).sum()
    no_spec = (in_pool & ~d["true_has_spec"]).sum()
    zero_direct = (in_pool & d["true_has_spec"] & (d["true_direct"] <= 0.05)).sum()
    lines = [
        f"  rank 1                        : {top1:4d} ({top1 / n:6.1%})",
        f"  rank 2-{k}                     : {(in_pool & (d['rank'] > 1) & (d['rank'] <= k)).sum():4d}",
        f"  in pool but rank > {k}         : {beyond:4d} ({beyond / n:6.1%})",
        f"  not in candidate pool         : {miss_pool:4d} ({miss_pool / n:6.1%})",
        f"  truth has no library spectra  : {no_spec:4d}",
        f"  truth spectra but direct<=0.05: {zero_direct:4d}  (other polarity / instrument?)",
        f"  median candidates             : {int(d['n_candidates'].median())}",
    ]
    return "\n".join(lines)
