"""Landslide isolation concentrates on single-access mountain roads

Author: Rakibul Ahasan
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = "EDTable1_global_summary"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--data", default=str(REPO / "data" / "figures" / "tables"))
    ap.add_argument("--pipeline", action="store_true")
    a = ap.parse_args()
    data_root = REPO / "data" / "processed" if a.pipeline else Path(a.data)
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path[:0] = [str(REPO / "common"), str(REPO / "figures" / "plotting")]
    import landslide_frame as fr
    import extended_data_figs as edf

    fig, df = edf.build_edtable1(data_root)
    df.to_csv(Path(a.out) / f"{NAME}.csv", index=False)
    png, _ = fr.save_figure(fig, a.out, NAME)
    print(png)


if __name__ == "__main__":
    main()
