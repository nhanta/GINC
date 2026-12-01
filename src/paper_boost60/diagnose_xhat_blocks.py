"""Assemble per-block X-hat dumps of a multi-block cell into one matrix.

Each block of a cell is decoded on its load window and kept on its core.
The dump of a block (GINC_LS_HYBRID_XHAT_DUMP with "{D}") holds X-hat over the
load window; this script takes the core columns of every block and writes
one (haplotypes, sites) matrix that diagnose_xhat.py can read.

    --block FILE:LOAD_START:CORE_START:CORE_END   (repeat, site indices)
"""
import argparse
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", action="append", required=True)
    ap.add_argument("--n-sites", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    full = None
    covered = torch.zeros(a.n_sites, dtype=torch.bool)
    for spec in a.block:
        path, load_start, core_start, core_end = spec.rsplit(":", 3)
        load_start, core_start, core_end = int(load_start), int(core_start), int(core_end)
        x = torch.load(path, map_location="cpu")["xhat"].float()
        lo, hi = core_start - load_start, core_end - load_start
        if lo < 0 or hi > x.shape[1]:
            raise ValueError(f"{path}: core [{core_start},{core_end}) outside load width {x.shape[1]}")
        if full is None:
            full = torch.full((x.shape[0], a.n_sites), float("nan"))
        if x.shape[0] != full.shape[0]:
            raise ValueError(f"{path}: {x.shape[0]} haplotypes, expected {full.shape[0]}")
        full[:, core_start:core_end] = x[:, lo:hi]
        covered[core_start:core_end] = True
        print(f"{path}: load_start={load_start} width={x.shape[1]} core=[{core_start},{core_end})")
    if not bool(covered.all()):
        raise ValueError(f"{int((~covered).sum())} sites not covered by any core")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"xhat": full}, a.out)
    print(f"wrote {a.out} shape={tuple(full.shape)}")


if __name__ == "__main__":
    main()
