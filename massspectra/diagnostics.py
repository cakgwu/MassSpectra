"""Per-molecule tables: miss analysis, validation results and predictions.

diagnose()          one row per validation molecule: was the true structure a
                    candidate, its rank, its feature values (runs/diag_*.csv).
summarize()         the short breakdown printed by `validate`.
results_table()     validation: unknown spectrum, the model's guess, correct or
                    not, and the true compound (runs/results_<mode>_*.csv).
predictions_table() test set: unknown spectrum and the top guesses with their
                    scores; correctness is unknown there (runs/predictions_*.csv).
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


def _source(lib, pos):
    """'training' (has spectra), 'external' (pool), 'enumerated' (generated) or 'pubchem'."""
    if getattr(lib, "is_pc", None) is not None and lib.is_pc[pos]:
        return "pubchem"
    if getattr(lib, "is_enum", None) is not None and lib.is_enum[pos]:
        return "enumerated"
    return "external" if lib.is_external[pos] else "training"


def results_table(ctx, truth, cfg, mode=""):
    """Validation results: one row per held-out molecule.

    Columns: the unknown (spectra count, adducts, precursor, neutral mass, top
    peaks), the model's top guess (SMILES, InChIKey14, score, source), whether
    it is correct, the true structure's rank (0 = not in the top 25) and the
    true compound (SMILES, InChIKey14).
    """
    lib = ctx["lib"]
    truth_smiles = ctx.get("truth_smiles", {})
    rows = []
    for mol in ctx["order"]:
        f = ctx["feats"][mol]
        q = ctx.get("queries", {}).get(mol, {})
        s = score(f, ctx, cfg)
        order = np.argsort(-s, kind="stable")
        true_key = truth.get(mol)
        r = {"mode": mode, "molecule_id": mol, **q}
        if len(order):
            g = order[0]
            r.update(guess_smiles=lib.smiles[f["idx"][g]], guess_ik14=lib.ik14[f["idx"][g]],
                     guess_score=round(float(s[g]), 4), guess_source=_source(lib, f["idx"][g]))
        else:
            r.update(guess_smiles="", guess_ik14="", guess_score=np.nan, guess_source="")
        keys = lib.ik14[f["idx"][order]]
        hit = np.flatnonzero(keys == true_key)
        rank = int(hit[0]) + 1 if len(hit) else 0
        r.update(correct=bool(rank == 1),
                 true_rank=rank if rank <= cfg.top_k else 0,
                 true_in_candidates=bool(len(hit)),
                 correct_smiles=truth_smiles.get(mol, ""), correct_ik14=true_key)
        rows.append(r)
    return pd.DataFrame(rows)


def predictions_table(ctx, cfg, k=5):
    """Test-set predictions: the unknown and its top-k guesses with scores."""
    lib = ctx["lib"]
    rows = []
    for mol in ctx["order"]:
        f = ctx["feats"][mol]
        q = ctx.get("queries", {}).get(mol, {})
        s = score(f, ctx, cfg)
        order = np.argsort(-s, kind="stable")[:k]
        r = {"molecule_id": mol, **q, "n_candidates": len(f["idx"])}
        for i, g in enumerate(order, 1):
            pos = f["idx"][g]
            r[f"guess{i}_smiles"] = lib.smiles[pos]
            r[f"guess{i}_score"] = round(float(s[g]), 4)
            r[f"guess{i}_source"] = _source(lib, pos)
        rows.append(r)
    return pd.DataFrame(rows)
