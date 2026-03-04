#!/usr/bin/env python3
"""
make_fig2.py

Generates Figure 2: representative single-breath waveforms for three scenarios:
(A) symmetric mechanics, (B) compliance-dominant heterogeneity, (C) resistance-dominant heterogeneity.

Outputs PNG and (optionally) PDF.

Expected to be in the same folder as:
- mp_partitioning_v2.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Ensure local import works when running from elsewhere
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from mp_partitioning_v2_FIXED import VentSettings, Compartment, simulate_breath_two_compartments


def _simulate_case(label: str, c1: float, r1: float, c2: float, r2: float, vent: VentSettings):
    comp1 = Compartment(C=float(c1), R=float(r1))
    comp2 = Compartment(C=float(c2), R=float(r2))
    res = simulate_breath_two_compartments(comp1, comp2, vent=vent, return_time_series=True)

    # Convenience: derived totals
    t = res["t"]
    Vtot = res["V1"] + res["V2"]
    return {
        "label": label,
        "params": {"C1": c1, "R1": r1, "C2": c2, "R2": r2},
        "PI": float(res["PI"]),
        "MP": float(res["MPtotal_Jmin"]),
        "t": t,
        "Paw": res["Paw"],
        "Ftot": res["Ftot"],
        "F1": res["F1"],
        "F2": res["F2"],
        "V1": res["V1"],
        "V2": res["V2"],
        "Vtot": Vtot,
        "n_insp": int(res["n_insp"]),
        "vent": vent,
    }


def main():
    ap = argparse.ArgumentParser(description="Generate Figure 2 waveforms (3 scenarios).")
    ap.add_argument("--out_png", default="Figure2.png", help="Output PNG filename.")
    ap.add_argument("--out_pdf", default="Figure2.pdf", help="Output PDF filename (set empty to skip).")
    ap.add_argument("--annotate", choices=["none","params"], default="none",
                    help="Annotate panels with parameter text inside axes.")
    ap.add_argument("--dpi", type=int, default=300, help="PNG DPI.")
    ap.add_argument("--tmax", type=float, default=None, help="Optional x-axis max time (s).")
    args = ap.parse_args()

    # Baseline vent + compartment 1 mechanics (as in manuscript)
    vent = VentSettings(VT=0.45, Ti=1.0, RR=18.0, PEEP=8.0, dt=0.001)
    C1, R1 = 0.04, 8.0

    # Cases chosen to match the manuscript narrative (approximate PI targets)
    # A: symmetric
    caseA = _simulate_case("A  Symmetric", C1, R1, C1, R1, vent)

    # B: compliance-dominant heterogeneity with similar resistances -> PI ~ 0.67
    #    (C2/C1=0.45, R2/R1=1.0)
    caseB = _simulate_case("B  Compliance-dominant", C1, R1, C1 * 0.45, R1 * 1.0, vent)

    # C: resistance-dominant heterogeneity with similar compliances -> PI ~ 0.58
    #    (C2/C1=1.0, R2/R1=2.4)
    caseC = _simulate_case("C  Resistance-dominant", C1, R1, C1 * 1.0, R1 * 2.4, vent)

    cases = [caseA, caseB, caseC]

    # Figure layout: 3 columns (A,B,C), each with 3 stacked axes (Paw; flows; volumes)
    fig = plt.figure(figsize=(12.5, 7.2))
    gs = fig.add_gridspec(nrows=3, ncols=3, height_ratios=[1.0, 1.2, 1.2], hspace=0.18, wspace=0.22)

    axes = np.empty((3, 3), dtype=object)
    for r in range(3):
        for c in range(3):
            axes[r, c] = fig.add_subplot(gs[r, c], sharex=axes[0, c] if r > 0 else None)

    # ---- Determine common axis limits (improves visual comparability) ----
    if args.tmax is None:
        tmax_global = float(cases[0]["t"][-1])
    else:
        tmax_global = float(args.tmax)

    def _slice_up_to(t, x, tmax):
        m = t <= tmax
        return x[m]

    paw_all = np.concatenate([_slice_up_to(c["t"], c["Paw"], tmax_global) for c in cases])
    flow_all = np.concatenate([
        np.concatenate([
            _slice_up_to(c["t"], c["Ftot"], tmax_global),
            _slice_up_to(c["t"], c["F1"], tmax_global),
            _slice_up_to(c["t"], c["F2"], tmax_global),
        ])
        for c in cases
    ])
    vol_all = np.concatenate([
        np.concatenate([
            _slice_up_to(c["t"], c["Vtot"], tmax_global),
            _slice_up_to(c["t"], c["V1"], tmax_global),
            _slice_up_to(c["t"], c["V2"], tmax_global),
        ])
        for c in cases
    ])

    def _pad_limits(x, frac=0.06):
        xmin = float(np.nanmin(x))
        xmax = float(np.nanmax(x))
        span = max(1e-9, xmax - xmin)
        return xmin - frac * span, xmax + frac * span

    paw_lim = _pad_limits(paw_all)
    flow_lim = _pad_limits(flow_all)
    vol_lim = _pad_limits(vol_all)

    # Plot each case
    for col, case in enumerate(cases):
        t = case["t"]
        tmax = tmax_global

        # Inspiration shading (optional, subtle)
        Ti = case["vent"].Ti
        for row in range(3):
            axes[row, col].axvspan(0.0, Ti, alpha=0.08, linewidth=0)

        # Row 0: Paw
        ax = axes[0, col]
        ax.plot(t, case["Paw"], linewidth=1.6, label="Paw")
        ax.set_xlim(0.0, tmax)
        ax.set_ylim(*paw_lim)
        ax.grid(True, alpha=0.25)

        # Row 1: flows
        ax = axes[1, col]
        ax.plot(t, case["Ftot"], linewidth=1.6, label="Ftot", zorder=2)

        # If perfectly symmetric, F1 and F2 overlap; use dashed style for F1 so it remains visible.
        overlap_F = np.allclose(case["F1"], case["F2"], rtol=1e-8, atol=1e-10)
        ls1 = "--" if overlap_F else "-"
        ax.plot(t, case["F2"], linewidth=1.2, label="F2", zorder=3)
        ax.plot(t, case["F1"], linewidth=1.2, label="F1", linestyle=ls1, zorder=4)

        ax.set_ylim(*flow_lim)
        ax.grid(True, alpha=0.25)

        # Row 2: volumes
        ax = axes[2, col]
        ax.plot(t, case["Vtot"], linewidth=1.6, label="Vtot", zorder=2)

        overlap_V = np.allclose(case["V1"], case["V2"], rtol=1e-8, atol=1e-10)
        ls1 = "--" if overlap_V else "-"
        ax.plot(t, case["V2"], linewidth=1.2, label="V2", zorder=3)
        ax.plot(t, case["V1"], linewidth=1.2, label="V1", linestyle=ls1, zorder=4)

        ax.set_ylim(*vol_lim)
        ax.grid(True, alpha=0.25)

        # Panel header text (with a light background to avoid overlap)
        C2r = case["params"]["C2"] / case["params"]["C1"]
        R2r = case["params"]["R2"] / case["params"]["R1"]
        label_main = case["label"].split("  ", 1)
        panel_letter = label_main[0].strip()  # "A" / "B" / "C"
        panel_name = label_main[1].strip() if len(label_main) > 1 else case["label"]

        axes[0, col].set_title(f"{panel_letter}  {panel_name}", loc="left", fontsize=11, pad=6)

        if args.annotate == "params":
            header = (
                f"C2/C1={C2r:.2f},  R2/R1={R2r:.2f}\n"
                f"PI={case['PI']:.3f},  MP={case['MP']:.2f} J/min"
            )
            axes[0, col].text(
                0.02, 0.92, header,
                transform=axes[0, col].transAxes,
                va="top", ha="left", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.75),
            )


        # Legends: keep compact (only on lower axes to avoid clutter)
        axes[1, col].legend(loc="upper right", fontsize=8, frameon=False, handlelength=2.2)
        axes[2, col].legend(loc="upper right", fontsize=8, frameon=False, handlelength=2.2)

        # Hide x tick labels on upper rows
        axes[0, col].tick_params(labelbottom=False)
        axes[1, col].tick_params(labelbottom=False)

        # Reduce repeated axis labels (keep only left column y-labels, bottom row x-labels)
        if col == 0:
            axes[0, col].set_ylabel("Paw (cmH2O)")
            axes[1, col].set_ylabel("Flow (L/s)")
            axes[2, col].set_ylabel("Volume (L)")
        else:
            axes[0, col].set_ylabel("")
            axes[1, col].set_ylabel("")
            axes[2, col].set_ylabel("")

        axes[2, col].set_xlabel("Time (s)")

    # Tight layout without a global title (caption goes in the manuscript)
    fig.align_ylabels(axes[:, 0])

    out_png = Path(args.out_png)
    fig.savefig(out_png, dpi=int(args.dpi), bbox_inches="tight")
    print(f"Saved PNG: {out_png.resolve()}")

    if args.out_pdf:
        out_pdf = Path(args.out_pdf)
        fig.savefig(out_pdf, bbox_inches="tight")
        print(f"Saved PDF: {out_pdf.resolve()}")

    plt.close(fig)


if __name__ == "__main__":
    main()

