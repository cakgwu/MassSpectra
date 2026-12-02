"""MassSpectra command line.

  python main.py inspect                      # schema, counts, adducts
  python main.py validate --n-mols 300        # local MRR@25 on held-out structures
  python main.py predict                      # writes submission.csv
  python main.py check submission.csv         # rule check before upload
  python main.py sweep --grid w_analog=0,0.5,1 --grid w_nospec=0,0.1 --blend 0.25
  any command: --data-dir PATH  --set ppm_tol=8 --set w_nl=0.5
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

from massspectra import VERSION, PROJECT
from massspectra.config import Config
from massspectra.data import open_sources
from massspectra.diagnostics import diagnose, summarize
from massspectra.metric import mrr_at_k
from massspectra.pipeline import predict, rank, validate, validation_contexts
from massspectra.submission import write_submission, check_submission

ROOT = Path(__file__).resolve().parent


def cmd_inspect(args, cfg):
    d, train, test = open_sources(args.data_dir)
    print(f"data dir: {d}")
    for name, src in (("train", train), ("test", test)):
        print(f"{name}.parquet: {src.num_rows:,} rows")
        print("  columns:", ", ".join(src.columns))
    t = test.read(["molecule_id", "adduct", "ionization_mode", "instrument_type"])
    print(f"test molecules: {t['molecule_id'].nunique()}")
    print("test adducts:\n" + t["adduct"].value_counts().to_string())
    print("test spectra per molecule:\n" + t.groupby("molecule_id").size().describe().to_string())


def cmd_validate(args, cfg):
    d, train, _ = open_sources(args.data_dir)
    t0 = time.time()
    res, ctxs, truth = validate(train, cfg, n_mols=args.n_mols, mode=args.mode,
                                instrument=args.instrument or None, ingest_lib=args.ingest_lib)
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for m, ctx in ctxs.items():
        d = diagnose(ctx, truth, cfg)
        d.to_csv(out / f"diag_{m}_{stamp}.csv", index=False)
        print(f"[diagnose:{m}]\n{summarize(d, cfg.top_k)}")
    if len(res) == 2:
        b = args.blend * res["library"]["mrr@25"] + (1 - args.blend) * res["unseen"]["mrr@25"]
        print(f"[validate] blend({args.blend:g} library) mrr@25={b:.4f}")
    rec = {"version": VERSION, "config": cfg.as_dict(), "n_mols": args.n_mols,
           "results": res, "seconds": round(time.time() - t0)}
    (out / f"validate_{stamp}.json").write_text(json.dumps(rec, indent=2))
    print(f"saved runs/validate_{stamp}.json")


def cmd_sweep(args, cfg):
    """Prepare validation once, then re-rank over a grid of scoring weights."""
    d, train, _ = open_sources(args.data_dir)
    ctxs, truth = validation_contexts(train, cfg, n_mols=args.n_mols, mode="both",
                                      instrument=args.instrument or None)
    names, values = [], []
    for g in args.grid:
        k, _, v = g.partition("=")
        names.append(k.strip())
        values.append([x for x in v.split(",") if x.strip()])
    rows = []
    for combo in itertools.product(*values):
        c = Config(**cfg.as_dict()).update([f"{n}={v}" for n, v in zip(names, combo)])
        lib_s = mrr_at_k(rank(ctxs["library"], c)[1], truth, c.top_k)["mrr@25"]
        uns_s = mrr_at_k(rank(ctxs["unseen"], c)[1], truth, c.top_k)["mrr@25"]
        rows.append(dict(zip(names, combo), library=lib_s, unseen=uns_s,
                         blend=args.blend * lib_s + (1 - args.blend) * uns_s))
    import pandas as pd
    tab = pd.DataFrame(rows).sort_values("blend", ascending=False)
    print(tab.head(args.show).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    tab.to_csv(out / f"sweep_{stamp}.csv", index=False)
    print(f"saved runs/sweep_{stamp}.csv  (best: " + ", ".join(
        f"{n}={tab.iloc[0][n]}" for n in names) + ")")


def cmd_predict(args, cfg):
    d, train, test = open_sources(args.data_dir)
    test_df = test.read(test.columns)
    sub, _ = predict(test_df, train, cfg)
    out = Path(args.out)
    write_submission(sub, out)
    probs = check_submission(out, test_df["molecule_id"].unique())
    print(f"wrote {out} ({len(sub)} rows)" + (" OK" if not probs else f" PROBLEMS: {probs}"))


def cmd_check(args, cfg):
    expected = None
    try:
        _, _, test = open_sources(args.data_dir)
        expected = test.read(["molecule_id"])["molecule_id"].unique()
    except FileNotFoundError:
        pass
    probs = check_submission(args.file, expected)
    print("OK" if not probs else "\n".join(probs))
    return 1 if probs else 0


def main(argv=None):
    p = argparse.ArgumentParser(prog=PROJECT, description=f"{PROJECT} V{VERSION}")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    v = sub.add_parser("validate")
    v.add_argument("--n-mols", type=int, default=300)
    v.add_argument("--mode", choices=["library", "unseen", "both"], default="both")
    v.add_argument("--instrument", default="timsTOF", help="'' for all instruments")
    v.add_argument("--ingest-lib", default=None)
    v.add_argument("--blend", type=float, default=0.25, help="share of class-1-like molecules")
    sw = sub.add_parser("sweep")
    sw.add_argument("--n-mols", type=int, default=300)
    sw.add_argument("--instrument", default="timsTOF")
    sw.add_argument("--grid", action="append", default=[], metavar="NAME=v1,v2,...")
    sw.add_argument("--blend", type=float, default=0.25)
    sw.add_argument("--show", type=int, default=15)
    pr = sub.add_parser("predict")
    pr.add_argument("--out", default=str(ROOT / "submission.csv"))
    c = sub.add_parser("check")
    c.add_argument("file")
    args = p.parse_args(argv)
    cfg = Config().update(args.set)
    print(f"{PROJECT} V{VERSION}")
    return {"inspect": cmd_inspect, "validate": cmd_validate,
            "predict": cmd_predict, "check": cmd_check, "sweep": cmd_sweep}[args.cmd](args, cfg) or 0


if __name__ == "__main__":
    sys.exit(main())
