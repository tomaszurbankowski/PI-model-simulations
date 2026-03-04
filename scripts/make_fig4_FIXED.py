#!/usr/bin/env python3
"""Generate Figure 4 (PI vs MPtotal) and highlight an MP-matched pair with maximal ΔPI.

Compatible with outputs from `run_sweep_v2_FIXED.py`.

Usage:
  python3 make_fig4.py

Inputs (expected in the same folder):
  - sweep_PI_MP.csv

Outputs (written next to this script):
  - figure4_PI_vs_MP.png
  - figure4_PI_vs_MP.pdf
  - mp_matched_high_dPI_pairs.csv  (recreated if missing)

Notes
-----
We define an MP-matched pair as two grid points with MPtotal within ±5% of each other.
Among all MP-matched pairs, we select the pair with the maximum absolute ΔPI and
highlight it on the scatter plot.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of the columns found: {candidates}. Available: {list(df.columns)}")


def _find_max_dpi_pair(mp: np.ndarray, pi: np.ndarray, tol: float = 0.05) -> dict:
    """Return info for the MP-matched pair with maximal |ΔPI|.

    Parameters
    ----------
    mp, pi : 1D arrays of equal length
    tol : relative tolerance, e.g. 0.05 for ±5%

    Returns
    -------
    dict with indices (original), MP/PI values, and Δ metrics.
    """
    n = mp.size
    order = np.argsort(mp)
    mp_s = mp[order]
    pi_s = pi[order]

    best = {
        "found": False,
        "i": None,
        "j": None,
        "MP_i": None,
        "MP_j": None,
        "PI_i": None,
        "PI_j": None,
        "dPI": -np.inf,
        "dMP_abs": None,
        "dMP_rel": None,
        "MP_ref": None,
    }

    # Optional: also record all qualifying pairs (often ~1k for this sweep)
    rows = []

    for ii in range(n):
        mp_i = mp_s[ii]
        lo = mp_i * (1.0 - tol)
        hi = mp_i * (1.0 + tol)
        j0 = np.searchsorted(mp_s, lo, side="left")
        j1 = np.searchsorted(mp_s, hi, side="right")

        # compare only with jj > ii
        start = max(ii + 1, j0)
        for jj in range(start, j1):
            dPI = float(abs(pi_s[jj] - pi_s[ii]))
            if dPI <= 0.4:
                continue

            mp_j = mp_s[jj]
            dMP_abs = float(abs(mp_j - mp_i))
            dMP_rel = float(dMP_abs / mp_i) if mp_i != 0 else np.nan

            oi = int(order[ii])
            oj = int(order[jj])

            rows.append(
                {
                    "idx_a": oi,
                    "idx_b": oj,
                    "MP_a": float(mp_i),
                    "MP_b": float(mp_j),
                    "PI_a": float(pi_s[ii]),
                    "PI_b": float(pi_s[jj]),
                    "dPI": dPI,
                    "dMP_abs": dMP_abs,
                    "dMP_rel": dMP_rel,
                    "MP_ref": float(mp_i),
                }
            )

            if dPI > best["dPI"]:
                best.update(
                    {
                        "found": True,
                        "i": oi,
                        "j": oj,
                        "MP_i": float(mp_i),
                        "MP_j": float(mp_j),
                        "PI_i": float(pi_s[ii]),
                        "PI_j": float(pi_s[jj]),
                        "dPI": dPI,
                        "dMP_abs": dMP_abs,
                        "dMP_rel": dMP_rel,
                        "MP_ref": float(mp_i),
                    }
                )

    return best, rows


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    csv_path = out_dir / "sweep_PI_MP.csv"
    pairs_path = out_dir / "mp_matched_high_dPI_pairs.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path.name}. First run: python3 run_sweep_v2_FIXED.py (same folder)."
        )

    df = pd.read_csv(csv_path)

    mp_col = _pick_col(df, ["MPtotal_Jmin", "MP_total_J_min", "MP_total", "MPtotal"])
    pi_col = _pick_col(df, ["PI", "pi"])

    mp = df[mp_col].to_numpy(dtype=float)
    pi = df[pi_col].to_numpy(dtype=float)

    best, rows = _find_max_dpi_pair(mp, pi, tol=0.05)

    # Save pairs CSV (reproducible artifact for the manuscript text/figure)
    if rows:
        pairs_df = pd.DataFrame(rows).sort_values(["dPI", "dMP_rel"], ascending=[False, True])
        pairs_df.to_csv(pairs_path, index=False)
    else:
        # still create an empty file with headers
        pairs_df = pd.DataFrame(
            columns=["idx_a", "idx_b", "MP_a", "MP_b", "PI_a", "PI_b", "dPI", "dMP_abs", "dMP_rel", "MP_ref"]
        )
        pairs_df.to_csv(pairs_path, index=False)

    # Plot
    fig = plt.figure(figsize=(8.0, 6.0))
    ax = fig.add_subplot(111)

    ax.scatter(mp, pi, s=12, alpha=0.6)

    if best["found"]:
        mp_a, mp_b = best["MP_i"], best["MP_j"]
        pi_a, pi_b = best["PI_i"], best["PI_j"]

        ax.scatter([mp_a, mp_b], [pi_a, pi_b], s=90, marker="o")
        ax.plot([mp_a, mp_b], [pi_a, pi_b], linewidth=1.7)
        ax.text(mp_a, pi_a, "A", fontsize=12, ha="right", va="bottom")
        ax.text(mp_b, pi_b, "B", fontsize=12, ha="left", va="bottom")

    ax.set_xlabel(r"$MP_{total}$ (J/min)")
    ax.set_ylabel("PI")
    # Intentionally no title (use the manuscript caption instead).

    out_png = out_dir / "figure4_PI_vs_MP.png"
    out_pdf = out_dir / "figure4_PI_vs_MP.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    print(f"Wrote: {out_png.name}, {out_pdf.name}")
    print(f"Saved/updated: {pairs_path.name} ({len(pairs_df)} qualifying pairs)")
    if best["found"]:
        print(
            "Highlighted pair: "
            f"MP={best['MP_i']:.3f} vs {best['MP_j']:.3f} J/min (ΔMP={best['dMP_rel']*100:.2f}%), "
            f"PI={best['PI_i']:.3f} vs {best['PI_j']:.3f} (ΔPI={best['dPI']:.3f})"
        )


if __name__ == "__main__":
    main()
