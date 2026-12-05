"""MassSpectra command line.

  python main.py inspect                      # schema, counts, adducts
  python main.py validate --n-mols 300        # local MRR@25 on held-out structures
  python main.py validate --sample-from external   # held-out natural products (novel mode)
  python main.py sweep --grid w_ent=0,0.5,1 --grid w_nospec=0,0.1
  python main.py predict                      # writes submission.csv
  python main.py check submission.csv         # rule check before upload
  python main.py make-testset --name bench400  # fixed Kaggle-shaped benchmark (V1.4)
  python main.py evaluate --testset bench400   # score it: overall, per class, per slice
  python main.py make-testset --name np200 --ingest-lib enveda-np-examples --n-mols 200 --mix 0.25,0.75,0
  python main.py fragments                     # building blocks of enveda-180 (V1.6)

Global options (before the command):
  --data-dir PATH     folder with train.parquet / test.parquet
  --set NAME=VALUE    override any Config field (repeatable)
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import pandas as pd

from massspectra import VERSION, PROJECT
from massspectra.benchmark import (blind_sources, benchmark_results, estimate_kaggle, evaluate_context,
                                   make_testset, slice_report)
from massspectra.config import Config
from massspectra.data import add_external_spectra, load_external_pool, open_sources
from massspectra.diagnostics import diagnose, predictions_table, results_table, summarize
from massspectra.metric import mrr_at_k
from massspectra.pipeline import prepare, rank, validate, validation_contexts
from massspectra.submission import write_submission, check_submission

ROOT = Path(__file__).resolve().parent       # project root; runs/ and submission.csv go here


def _runs_dir():
    """runs/ folder for validation and sweep records (created on demand)."""
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    return out


def cmd_inspect(args, cfg):
    """Print file schemas, row counts and the test set's adducts."""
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
    """Score held-out training structures; print diagnostics; save a JSON record."""
    d, train, _ = open_sources(args.data_dir)
    train = add_external_spectra(train, cfg.external_spectra, d, cfg.spectra_sources)   # V1.5
    t0 = time.time()
    ext = load_external_pool(cfg.external_pool, d, sources=cfg.external_sources,
                             priors=cfg.priors)
    # 'all' (library/unseen/novel) needs an external pool; otherwise library/unseen
    mode = args.mode or ("all" if ext is not None else "both")
    res, ctxs, truth = validate(train, cfg, n_mols=args.n_mols, mode=mode,
                                instrument=args.instrument or None, ingest_lib=args.ingest_lib,
                                external=ext, sample_from=args.sample_from)
    out = _runs_dir()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for m, ctx in ctxs.items():
        dg = diagnose(ctx, truth, cfg)
        dg.to_csv(out / f"diag_{m}_{stamp}.csv", index=False)
        print(f"[diagnose:{m}]\n{summarize(dg, cfg.top_k)}")
        # Unknown spectrum -> guess -> correct? -> true compound, one row per molecule
        rt = results_table(ctx, truth, cfg, mode=m)
        rt.to_csv(out / f"results_{m}_{stamp}.csv", index=False)
        print(f"[results:{m}] {int(rt['correct'].sum())}/{len(rt)} correct at rank 1 "
              f"-> runs/results_{m}_{stamp}.csv")
    # Blend approximates the Kaggle mix: class-1 share + the rest from novel/unseen
    other = "novel" if "novel" in res else "unseen"
    if "library" in res and other in res:
        b = args.blend * res["library"]["mrr@25"] + (1 - args.blend) * res[other]["mrr@25"]
        print(f"[validate] blend({args.blend:g} library + {1 - args.blend:g} {other}) mrr@25={b:.4f}")
        if other == "unseen":
            print("[validate] note: without an external pool 'unseen' over-rewards w_nospec")
    rec = {"version": VERSION, "config": cfg.as_dict(), "n_mols": args.n_mols,
           "sample_from": args.sample_from, "results": res, "seconds": round(time.time() - t0)}
    (out / f"validate_{stamp}.json").write_text(json.dumps(rec, indent=2))
    print(f"saved runs/validate_{stamp}.json")


def cmd_sweep(args, cfg):
    """Prepare validation once, then re-rank over a grid of scoring weights.

    Only weights used by pipeline.rank() can be swept (w_ent, w_analog,
    w_nospec, w_ppm, w_prior); anything else needs a new prepare().
    """
    d, train, _ = open_sources(args.data_dir)
    train = add_external_spectra(train, cfg.external_spectra, d, cfg.spectra_sources)   # V1.5
    ext = load_external_pool(cfg.external_pool, d, sources=cfg.external_sources,
                             priors=cfg.priors)
    bench = None
    if args.testset:                                   # sweep on a fixed benchmark
        ctx, truth, answers, _ = evaluate_context(train, cfg, args.testset, external=ext)
        bench = (ctx, answers)
    else:
        ctxs, truth = validation_contexts(train, cfg, n_mols=args.n_mols,
                                          mode="all" if ext is not None else "both",
                                          instrument=args.instrument or None, external=ext,
                                          sample_from=args.sample_from)
        other = "novel" if "novel" in ctxs else "unseen"
    # --grid name=v1,v2,... -> parallel lists of names and value lists
    names, values = [], []
    for g in args.grid:
        k, _, v = g.partition("=")
        names.append(k.strip())
        values.append([x for x in v.split(",") if x.strip()])
    rows = []
    for combo in itertools.product(*values):                 # every combination
        c = Config(**cfg.as_dict()).update([f"{n}={v}" for n, v in zip(names, combo)])
        r = dict(zip(names, combo))
        if bench:
            ctx, answers = bench
            res = benchmark_results(ctx, answers, c)
            for k, g in res.groupby("novelty_class"):
                r[f"class{k}"] = g["reciprocal_rank"].mean()
            r["bench"] = res["reciprocal_rank"].mean()     # the benchmark's own class mix
            r["blend"] = estimate_kaggle(res, c.kaggle_mix)  # sort key: est. Kaggle
        else:
            for m, ctx in ctxs.items():
                r[m] = mrr_at_k(rank(ctx, c)[1], truth, c.top_k)["mrr@25"]
            r["blend"] = args.blend * r["library"] + (1 - args.blend) * r[other]
        rows.append(r)
    tab = pd.DataFrame(rows).sort_values("blend", ascending=False)
    print(f"blend = {'est. Kaggle MRR@25 (kaggle_mix ' + cfg.kaggle_mix + ')' if bench else f'{args.blend:g} library + {1 - args.blend:g} {other}'}")
    print(tab.head(args.show).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    tab.to_csv(_runs_dir() / f"sweep_{stamp}.csv", index=False)
    print(f"saved runs/sweep_{stamp}.csv  (best: " + ", ".join(
        f"{n}={tab.iloc[0][n]}" for n in names) + ")")


def cmd_make_testset(args, cfg):
    """Build testsets/<name>/ from known training compounds (see benchmark.py)."""
    d, train, test = open_sources(args.data_dir)
    ext = load_external_pool(cfg.external_pool, d, sources=cfg.external_sources,
                             priors=cfg.priors)
    mix = [float(x) for x in args.mix.split(",")]
    make_testset(train, test, cfg, args.name, n_mols=args.n_mols, mix=mix, external=ext,
                 seed=args.seed, instrument=args.instrument or None,
                 ingest_lib=args.ingest_lib or None)


def cmd_fragments(args, cfg):
    """Build (or load) the building-block table for cfg.enum_libs and summarise it (V1.6)."""
    from massspectra.combine import load_fragment_table
    d, train, _ = open_sources(args.data_dir)
    t = load_fragment_table(train, cfg, d)
    if t is None:
        return 1
    print(t["kind"].value_counts().to_string())
    for side in ("acyl", "amine"):
        top = t.groupby(side)["inchikey14"].nunique().sort_values(ascending=False).head(8)
        print(f"most used {side} blocks:\n{top.to_string()}")


def cmd_pubchem(args, cfg):
    """Show the PubChem tier's arrays and a few rows (V1.9)."""
    from massspectra.pubchem import describe, find_tier
    folder = find_tier(cfg.pubchem_dir, args.data_dir)
    if folder is None:
        print("no PubChem tier found: put pc_mass.npy, pc_smiles.npy, pc_off.npy in data\\pubchem "
              "or pass --set pubchem_dir=PATH")
        return 1
    print(f"PubChem tier in {folder}")
    describe(folder)


def cmd_evaluate(args, cfg):
    """Score a saved test set; print per-class and per-slice MRR@25; save CSVs."""
    d, train, _ = open_sources(args.data_dir)
    train = add_external_spectra(train, cfg.external_spectra, d, cfg.spectra_sources)   # V1.5
    ext = load_external_pool(cfg.external_pool, d, sources=cfg.external_sources,
                             priors=cfg.priors)
    t0 = time.time()
    ctx, truth, answers, meta = evaluate_context(train, cfg, args.testset, external=ext)
    res = benchmark_results(ctx, answers, cfg)
    rep = slice_report(res)
    out = _runs_dir()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    res.to_csv(out / f"eval_{args.testset}_{stamp}_results.csv", index=False)
    rep.to_csv(out / f"eval_{args.testset}_{stamp}_slices.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"[evaluate] {args.testset}: {meta['n_mols']} molecules, mix {meta['mix']}, "
          f"seed {meta['seed']}")
    print(rep.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    overall = float(rep.iloc[0]["mrr@25"])
    est = estimate_kaggle(res, cfg.kaggle_mix)
    print(f"[evaluate] benchmark MRR@25 = {overall:.4f}")
    print(f"[evaluate] est. Kaggle MRR@25 = {est:.4f}  (kaggle_mix {cfg.kaggle_mix})")
    # Sources added after the test set was made can only add decoys here
    blind = blind_sources(res, ext)
    if blind:
        print(f"[evaluate] note: no answer in {args.testset} comes from {', '.join(blind)}; "
              f"the benchmark shows their decoy cost, not their coverage gain (Kaggle only)")
    rec = {"version": VERSION, "testset": args.testset, "testset_meta": meta,
           "config": cfg.as_dict(), "mrr@25": overall, "est_kaggle": est,
           "by_class": {str(k): float(v) for k, v in
                        res.groupby("novelty_class")["reciprocal_rank"].mean().items()},
           "seconds": round(time.time() - t0)}
    (out / f"eval_{args.testset}_{stamp}.json").write_text(json.dumps(rec, indent=2))
    print(f"saved runs/eval_{args.testset}_{stamp}_results.csv, _slices.csv, .json")


def cmd_predict(args, cfg):
    """Rank the test set and write submission.csv (format check only locally)."""
    d, train, test = open_sources(args.data_dir)
    train = add_external_spectra(train, cfg.external_spectra, d, cfg.spectra_sources)   # V1.5
    test_df = test.read(test.columns)
    ext = load_external_pool(cfg.external_pool, d, sources=cfg.external_sources,
                             priors=cfg.priors)
    ctx = prepare(test_df, train, cfg, external=ext)
    sub, _ = rank(ctx, cfg)
    out = Path(args.out)
    write_submission(sub, out)
    # Top guesses per test molecule with scores (answers are hidden, so no "correct")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    predictions_table(ctx, cfg).to_csv(_runs_dir() / f"predictions_{stamp}.csv", index=False)
    print(f"[predict] guesses per molecule -> runs/predictions_{stamp}.csv")
    probs = check_submission(out, test_df["molecule_id"].unique())
    print(f"wrote {out} ({len(sub)} rows)" + (" OK" if not probs else f" PROBLEMS: {probs}"))


def cmd_check(args, cfg):
    """Check a submission file against the rejection rules (exit code 1 on problems)."""
    expected = None
    try:
        _, _, test = open_sources(args.data_dir)
        expected = test.read(["molecule_id"])["molecule_id"].unique()
    except FileNotFoundError:
        pass                                                # check format only
    probs = check_submission(args.file, expected)
    print("OK" if not probs else "\n".join(probs))
    return 1 if probs else 0


def main(argv=None):
    """Parse arguments, build the Config, dispatch to a command."""
    p = argparse.ArgumentParser(prog=PROJECT, description=f"{PROJECT} V{VERSION}")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inspect")

    v = sub.add_parser("validate")
    v.add_argument("--n-mols", type=int, default=300)
    v.add_argument("--mode", choices=["library", "unseen", "novel", "both", "all"], default=None,
                   help="default: all with an external pool, else both")
    v.add_argument("--instrument", default="timsTOF", help="'' for all instruments")
    v.add_argument("--ingest-lib", default=None)
    v.add_argument("--sample-from", choices=["train", "external"], default="train",
                   help="external: held-out structures must also be in the external pool")
    v.add_argument("--blend", type=float, default=0.25, help="share of class-1-like molecules")

    sw = sub.add_parser("sweep")
    sw.add_argument("--n-mols", type=int, default=300)
    sw.add_argument("--instrument", default="timsTOF")
    sw.add_argument("--sample-from", choices=["train", "external"], default="train")
    sw.add_argument("--grid", action="append", default=[], metavar="NAME=v1,v2,...")
    sw.add_argument("--blend", type=float, default=0.25)
    sw.add_argument("--show", type=int, default=15)
    sw.add_argument("--testset", default=None, help="sweep on a saved benchmark instead")

    mt = sub.add_parser("make-testset")
    mt.add_argument("--name", required=True)
    mt.add_argument("--n-mols", type=int, default=400)
    mt.add_argument("--mix", default="0.25,0.5,0.25", help="shares of classes 1,2,3")
    mt.add_argument("--seed", type=int, default=42)
    mt.add_argument("--instrument", default="timsTOF", help="preferred instrument ('' = none)")
    mt.add_argument("--ingest-lib", default="",
                    help="draw molecules from one training library, e.g. enveda-180 (V1.6)")

    sub.add_parser("fragments", help="build/summarise the building-block table (V1.6)")
    sub.add_parser("pubchem", help="inspect the PubChem tier arrays (V1.9)")

    ev = sub.add_parser("evaluate")
    ev.add_argument("--testset", required=True)

    pr = sub.add_parser("predict")
    pr.add_argument("--out", default=str(ROOT / "submission.csv"))

    c = sub.add_parser("check")
    c.add_argument("file")

    args = p.parse_args(argv)
    cfg = Config().update(args.set)
    print(f"{PROJECT} V{VERSION}")
    commands = {"inspect": cmd_inspect, "validate": cmd_validate, "sweep": cmd_sweep,
                "predict": cmd_predict, "check": cmd_check,
                "make-testset": cmd_make_testset, "evaluate": cmd_evaluate,
                "fragments": cmd_fragments, "pubchem": cmd_pubchem}
    return commands[args.cmd](args, cfg) or 0


if __name__ == "__main__":
    sys.exit(main())
