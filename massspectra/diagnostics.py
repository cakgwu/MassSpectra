"""Why did a validation molecule miss?

diagnose() returns one row per validation molecule: whether the true
structure was among the candidates, its rank, and its feature values.
summarize() turns that table into the short breakdown printed by `validate`
(also saved as runs/diag_<mode>_<time>.csv).
"""

import numpy as np
import pandas as pd

from .pipeline import direct_score, score


def diagnose(ctx, truth, cfg):
    """Per-molecule miss analysis for one prepared validation context.

    ctx: from pipeline.prepare(); truth: {molecule_id: true InChIKey14}.
    """
    lib = ctx["lib"]
    rows = []
    for mol in ctx["order"]:
        f = ctx["feats"][mol]
        true_key = truth.get(mol)
        keys = lib.ik14[f["idx"]]                 # this molecule's candidates
        hit = np.flatnonzero(keys == true_key)    # where the truth sits (if at all)
        s = score(f, ctx, cfg)
        d = direct_score(f, cfg)
        r = {"molecule_id": mol, "true_ik14": true_key, "n_candidates": len(keys),
             "in_candidates": bool(len(hit)), "rank": 0, "true_has_spec": False,
             "true_direct": np.nan, "true_analog": np.nan,
             "best_direct": float(d.max(initial=0)), "top_score": float(s.max(initial=0))}
        if len(hit):
            j = hit[0]
            r["rank"] = int((s > s[j]).sum()) + 1          # 1 + number of candidates scored higher
            r["true_has_spec"] = bool(f["has_spec"][j])
            r["true_direct"] = float(d[j])
            r["true_analog"] = float(f["analog"][j])
        rows.append(r)
    return pd.DataFrame(rows)


def summarize(d, k=25):
    """Readable breakdown of a diagnose() table (rank 0 = not in candidates)."""
    n = len(d)
    if n == 0:
        return "no molecules"
    miss_pool = (~d["in_candidates"]).sum()       # truth never retrieved by mass
    in_pool = d["in_candidates"]
    beyond = (in_pool & (d["rank"] > k)).sum()    # retrieved but ranked out of the top k
    top1 = (d["rank"] == 1).sum()
    no_spec = (in_pool & ~d["true_has_spec"]).sum()
    # Truth has spectra but they barely match: usually other polarity or instrument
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
