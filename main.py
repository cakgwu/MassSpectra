"""MassSpectra command line.

  python main.py inspect                      # schema, counts, adducts
  python main.py validate --n-mols 300        # local MRR@25 on held-out structures
  python main.py predict                      # writes submission.csv
  python main.py check submission.csv         # rule check before upload
  any command: --data-dir PATH  --set ppm_tol=8 --set w_nl=0.5
"""

import argparse
import json
import sys
import time
from pathlib import Path

from massspectra import VERSION, PROJECT
from massspectra.config import Config
from massspectra.data import open_sources
from massspectra.pipeline import predict, validate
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
    res = validate(train, cfg, n_mols=args.n_mols, mode=args.mode,
                   instrument=args.instrument or None, ingest_lib=args.ingest_lib)
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rec = {"version": VERSION, "config": cfg.as_dict(), "n_mols": args.n_mols,
           "results": res, "seconds": round(time.time() - t0)}
    (out / f"validate_{stamp}.json").write_text(json.dumps(rec, indent=2))
    print(f"saved runs/validate_{stamp}.json")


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
    pr = sub.add_parser("predict")
    pr.add_argument("--out", default=str(ROOT / "submission.csv"))
    c = sub.add_parser("check")
    c.add_argument("file")
    args = p.parse_args(argv)
    cfg = Config().update(args.set)
    print(f"{PROJECT} V{VERSION}")
    return {"inspect": cmd_inspect, "validate": cmd_validate,
            "predict": cmd_predict, "check": cmd_check}[args.cmd](args, cfg) or 0


if __name__ == "__main__":
    sys.exit(main())
