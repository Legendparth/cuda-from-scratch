#!/usr/bin/env python3
"""Plots results/*.csv (latest row per kernel/version/size) into results/*.png. Needs pandas + matplotlib."""
import pathlib
import pandas as pd
import matplotlib.pyplot as plt

res = pathlib.Path(__file__).resolve().parent.parent / "results"
for csv in sorted(res.glob("*.csv")):
    df = pd.read_csv(csv)
    if csv.stem.startswith("mlp") or "pass" not in df.columns:
        continue
    df = df[df["pass"] == 1]
    df = df.groupby(["kernel", "version", "size"], as_index=False).last()
    for kernel, g in df.groupby("kernel"):
        piv = g.pivot(index="size", columns="version", values="metric")
        ax = piv.plot(kind="bar", figsize=(8, 4), rot=0)
        ax.set_ylabel(g["unit"].iloc[0])
        ax.set_title(f"{kernel} ({g['gpu'].iloc[0]})")
        plt.tight_layout()
        out = res / f"{kernel}.png"
        plt.savefig(out, dpi=120)
        plt.close()
        print("wrote", out)
