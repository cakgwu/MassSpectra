"""Train FPNet (V2.0): MS/MS spectrum -> Morgan fingerprint, on train.parquet.

  python scripts/train_fpnet.py --data-dir E:\\PycharmProjects\\casmi2026 --smoke     # 5-minute check
  python scripts/train_fpnet.py --data-dir E:\\PycharmProjects\\casmi2026             # benchmark model
  python scripts/train_fpnet.py --data-dir E:\\PycharmProjects\\casmi2026 --final     # Kaggle model

Steps:
1. Cache (once, data/fpnet/cache_*.npz): every training spectrum as sparse
   features (fpnet.featurize) and every structure's Morgan fingerprint
   (radius 2, 4,096 bits, RDKit), packed.
2. Split by STRUCTURE (InChIKey14), never by spectrum, so the model cannot
   memorise a structure from its other spectra. Validation = every structure
   of `enveda-np-examples` (Enveda's natural-product examples: np200 and
   np200g are built from them, so they stay honest benchmarks) + 1 % of the
   other structures. With --final the examples are trained on too (only the
   1 % stays out, to watch the loss): use that model for Kaggle only.
3. Train an MLP (fpnet.build_model) with BCE loss per bit, AdamW, one-cycle
   learning rate, bf16 autocast on CUDA. The epoch with the lowest validation
   loss (natural-product examples when held out, else the 1 % monitor set) is
   kept (early stopping): validation bottoms out around epoch 3 and then
   rises slowly as the network starts to memorise.
4. Save data/fpnet/fpnet.pt (weights) and fpnet_meta.json (settings, losses).
   Upload both as a private Kaggle dataset to use the model in the notebook.

Needs: torch (CUDA build for the GPU), scipy, pyarrow, RDKit.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from massspectra import fpnet as F   # noqa: E402

COLS = ["inchikey14", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities",
        "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ingest_lib"]


def build_cache(train_path, out_dir, max_spectra=0, log=print):
    """Sparse features (CSR arrays) for every spectrum + packed fingerprints per structure."""
    import pyarrow.parquet as pq
    t0 = time.time()
    pf = pq.ParquetFile(train_path)
    have = set(pf.schema_arrow.names)
    cols = [c for c in COLS if c in have]
    indptr, indices, values, keys, libs = [0], [], [], [], []
    smiles_of = {}
    n = 0
    for batch in pf.iter_batches(batch_size=100_000, columns=cols):
        df = batch.to_pandas()
        if max_spectra and n + len(df) > max_spectra:
            df = df.iloc[:max_spectra - n]
        for (i, v) in F.featurize_frame(df):
            indices.append(i.astype(np.int32))
            values.append(v.astype(np.float16))
            indptr.append(indptr[-1] + len(i))
        keys.extend(df["inchikey14"].astype(str).tolist())
        libs.extend(df["ingest_lib"].astype(str).tolist() if "ingest_lib" in df else [""] * len(df))
        for k, s in zip(df["inchikey14"].astype(str), df["normalized_smiles"]):
            smiles_of.setdefault(k, s)
        n += len(df)
        log(f"  features: {n:,} spectra ({time.time() - t0:.0f}s)")
        if max_spectra and n >= max_spectra:
            break
    structs = sorted(smiles_of)
    sid = {k: j for j, k in enumerate(structs)}
    spec_struct = np.array([sid[k] for k in keys], np.int32)
    log(f"  fingerprints: {len(structs):,} structures (RDKit Morgan r{F.FP_RADIUS}, {F.FP_BITS} bits)")
    fps = np.zeros((len(structs), F.FP_BITS // 8), np.uint8)
    step = 20_000
    for s in range(0, len(structs), step):
        part = structs[s:s + step]
        fps[s:s + len(part)] = np.packbits(F.morgan_bits([smiles_of[k] for k in part]), axis=1)
        log(f"  fingerprints: {min(s + step, len(structs)):,} ({time.time() - t0:.0f}s)")
    struct_libs = {}
    for k, l in zip(keys, libs):
        struct_libs.setdefault(k, set()).add(l)
    np_examples = np.array([("enveda-np-examples" in struct_libs[k]) for k in structs])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "cache_features.npz", indptr=np.asarray(indptr, np.int64),
             indices=np.concatenate(indices), values=np.concatenate(values),
             spec_struct=spec_struct)
    np.savez(out_dir / "cache_targets.npz", fps=fps, structs=np.array(structs),
             np_examples=np_examples)
    log(f"cache written to {out_dir} ({n:,} spectra, {len(structs):,} structures, "
        f"{time.time() - t0:.0f}s)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-dir", required=True, help="folder with train.parquet")
    p.add_argument("--out-dir", default=str(ROOT / "data" / "fpnet"))
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=2048)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--final", action="store_true",
                   help="also train on enveda-np-examples (Kaggle model; np200 no longer honest)")
    p.add_argument("--smoke", action="store_true", help="50,000 spectra, 1 epoch, separate cache")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)

    import scipy.sparse as sp
    import torch
    out_dir = Path(a.out_dir)
    cache_dir = out_dir / ("smoke_cache" if a.smoke else "cache")
    if a.smoke:
        a.epochs = 1
    if a.rebuild_cache or not (cache_dir / "cache_features.npz").exists():
        build_cache(Path(a.data_dir) / "train.parquet", cache_dir, 50_000 if a.smoke else 0)
    f = np.load(cache_dir / "cache_features.npz")
    t = np.load(cache_dir / "cache_targets.npz")
    X = sp.csr_matrix((f["values"].astype(np.float32), f["indices"], f["indptr"]),
                      shape=(len(f["indptr"]) - 1, F.FEATURE_DIM))
    spec_struct, fps, np_ex = f["spec_struct"], t["fps"], t["np_examples"]
    n_struct = len(fps)

    # --- split by structure ---
    rng = np.random.default_rng(a.seed)
    monitor = rng.random(n_struct) < 0.01
    val_struct = monitor | (np_ex & (not a.final))
    is_val = val_struct[spec_struct]
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    va_np = np.flatnonzero(is_val & np_ex[spec_struct])
    print(f"spectra: train {len(tr):,}, validation {len(va):,} "
          f"(of which enveda-np-examples {len(va_np):,}); structures held out "
          f"{int(val_struct.sum()):,} of {n_struct:,}" + (" [final]" if a.final else ""))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("WARNING: no CUDA GPU visible to PyTorch - training will be very slow")
    torch.manual_seed(a.seed)
    net = F.build_model(a.hidden, a.dropout).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(1, steps),
                                                pct_start=0.05)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else None

    def batch_tensors(rows):
        sub = X[rows].tocoo()
        xb = torch.zeros((len(rows), F.FEATURE_DIM), device=dev)
        xb[torch.from_numpy(sub.row).long().to(dev), torch.from_numpy(sub.col).long().to(dev)] = \
            torch.from_numpy(sub.data).to(dev)
        yb = np.unpackbits(fps[spec_struct[rows]], axis=1)[:, :F.FP_BITS]
        return xb, torch.from_numpy(yb.astype(np.float32)).to(dev)

    def evaluate(rows, limit=200_000):
        if not len(rows):
            return float("nan")
        rows = rows if len(rows) <= limit else rng.choice(rows, limit, replace=False)
        net.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for s in range(0, len(rows), 4096):
                xb, yb = batch_tensors(np.sort(rows[s:s + 4096]))
                with (torch.autocast(**amp) if amp else _null()):
                    out = net(xb)
                tot += float(loss_fn(out.float(), yb)) * len(xb)
                n += len(xb)
        net.train()
        return tot / n

    history = []
    best = (float("inf"), 0, None)          # (validation loss, epoch, weights) - early stopping
    watch = va_np if len(va_np) else va    # natural-product examples when held out
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        perm = rng.permutation(tr)
        run, k = 0.0, 0
        for s in range(0, len(perm), a.batch):
            rows = np.sort(perm[s:s + a.batch])
            xb, yb = batch_tensors(rows)
            with (torch.autocast(**amp) if amp else _null()):
                out = net(xb)
            loss = loss_fn(out.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += float(loss.detach())
            k += 1
            if k % 500 == 0:
                print(f"  epoch {ep} step {k:,}: train loss {run / k:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        vl, vnp = evaluate(va), evaluate(va_np)
        history.append({"epoch": ep, "train": run / max(k, 1), "val": vl, "val_np_examples": vnp})
        score = vnp if len(va_np) else vl
        mark = ""
        if score < best[0]:
            best = (score, ep, {k_: v.detach().cpu().clone() for k_, v in net.state_dict().items()})
            mark = "  <- best"
        print(f"epoch {ep}/{a.epochs}: train {run / max(k, 1):.4f}  val {vl:.4f}  "
              f"val (np examples) {vnp:.4f}  ({time.time() - t0:.0f}s){mark}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    name = "fpnet_smoke.pt" if a.smoke else "fpnet.pt"
    weights = best[2] if best[2] is not None else net.state_dict()
    torch.save(weights, out_dir / name)
    print(f"keeping epoch {best[1]} (validation {best[0]:.4f})")
    meta = {"feature_dim": F.FEATURE_DIM, "fp_bits": F.FP_BITS, "fp_radius": F.FP_RADIUS,
            "hidden": a.hidden, "dropout": a.dropout, "epochs": a.epochs, "batch": a.batch,
            "lr": a.lr, "final": a.final, "smoke": a.smoke, "n_train_spectra": int(len(tr)),
            "n_val_spectra": int(len(va)), "history": history,
            "best_epoch": best[1], "best_val": best[0],
            "summary": (f"{'final' if a.final else 'benchmark'} model, epoch {best[1]} of "
                        f"{a.epochs}, val loss {best[0]:.4f}" if history else "untrained")}
    (out_dir / name.replace(".pt", "_meta.json")).write_text(json.dumps(meta, indent=2))
    print(f"saved {out_dir / name} and its metadata ({time.time() - t0:.0f}s)")


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    main()
