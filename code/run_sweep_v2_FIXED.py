#!/usr/bin/env python3
"""
run_sweep_v2.py

Runs the 61×61 sweep over (C2/C1, R2/R1) in [0.25, 4.0] and saves results to CSV.
Also computes counts of MP-matched (±5%) pairs with large ΔPI (>0.4), matching the manuscript text.

Optionally performs a simple time-step sensitivity check (dt validation) on a representative
5×5 subset of the parameter grid.

Expected files in same folder:
- mp_partitioning_v2.py
"""

from __future__ import annotations

import argparse
import json
import os
import numpy as np
import pandas as pd



def _dtval_meta_dict(
    VT: float,
    Ti: float,
    RR: float,
    PEEP: float,
    C1: float,
    R1: float,
    dts: list[float],
    subset_ratios: list[float],
) -> dict:
    return {
        "VT": float(VT),
        "Ti": float(Ti),
        "RR": float(RR),
        "PEEP": float(PEEP),
        "C1": float(C1),
        "R1": float(R1),
        "dts": [float(x) for x in dts],
        "subset_ratios": [float(x) for x in subset_ratios],
    }


def _load_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _save_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def _maybe_run_dt_validation(
    *,
    VT: float,
    Ti: float,
    RR: float,
    PEEP: float,
    C1: float,
    R1: float,
    dts: list[float],
    subset_ratios: list[float],
    force: bool,
    skip: bool,
    out_csv: str = "dt_validation.csv",
    out_txt: str = "dt_validation_summary.txt",
    meta_path: str = "dt_validation_meta.json",
) -> None:
    """Run dt validation automatically unless skipped; reuse cached result when possible."""
    if skip:
        return

    meta_new = _dtval_meta_dict(VT=VT, Ti=Ti, RR=RR, PEEP=PEEP, C1=C1, R1=R1, dts=dts, subset_ratios=subset_ratios)
    meta_old = _load_json(meta_path)

    cached_ok = (
        (not force)
        and meta_old == meta_new
        and os.path.exists(out_csv)
        and os.path.exists(out_txt)
    )

    if cached_ok:
        # Keep console output lightweight but informative
        print("dt validation: using cached results (dt_validation.csv / dt_validation_summary.txt)")
        return

    _, summary = run_dt_validation(
        C1=C1, R1=R1, VT=VT, Ti=Ti, RR=RR, PEEP=PEEP, dts=list(dts), subset_ratios=list(subset_ratios),
        out_csv=out_csv, out_txt=out_txt
    )
    _save_json(meta_path, meta_new)
    print(summary.strip())
    print(f"Saved: {out_csv}, {out_txt}, {meta_path}")

from mp_partitioning_v2_FIXED import VentSettings, Compartment, simulate_breath_two_compartments


def run_dt_validation(
    C1: float,
    R1: float,
    VT: float,
    Ti: float,
    RR: float,
    PEEP: float,
    dts: list[float],
    subset_ratios: list[float],
    out_csv: str = "dt_validation.csv",
    out_txt: str = "dt_validation_summary.txt",
) -> tuple[pd.DataFrame, str]:
    """Run a small dt sensitivity check on a representative subset of (C2/C1, R2/R1).

    We treat the smallest dt in `dts` as the reference and report relative differences for
    MPtotal and PI for larger dt values.
    """
    dts_sorted = sorted(float(x) for x in dts)
    dt_ref = dts_sorted[0]

    # Compute results for each dt on the same subset grid
    rows = []
    for C2r in subset_ratios:
        for R2r in subset_ratios:
            c1 = Compartment(C=C1, R=R1)
            c2 = Compartment(C=C1 * float(C2r), R=R1 * float(R2r))

            # Reference
            vent_ref = VentSettings(VT=VT, Ti=Ti, RR=RR, PEEP=PEEP, dt=dt_ref)
            ref = simulate_breath_two_compartments(c1, c2, vent=vent_ref, return_time_series=False)
            mp_ref = float(ref["MPtotal_Jmin"])
            pi_ref = float(ref["PI"])

            for dt in dts_sorted:
                vent = VentSettings(VT=VT, Ti=Ti, RR=RR, PEEP=PEEP, dt=float(dt))
                res = simulate_breath_two_compartments(c1, c2, vent=vent, return_time_series=False)

                mp = float(res["MPtotal_Jmin"])
                pi = float(res["PI"])

                # Relative differences vs reference (guard against zero, though MP won't be zero here)
                mp_rel = (mp - mp_ref) / mp_ref if mp_ref != 0.0 else np.nan
                pi_rel = (pi - pi_ref) / pi_ref if pi_ref != 0.0 else np.nan

                rows.append(
                    {
                        "C2_over_C1": float(C2r),
                        "R2_over_R1": float(R2r),
                        "dt_s": float(dt),
                        "dt_ref_s": float(dt_ref),
                        "MPtotal_Jmin": mp,
                        "MPtotal_Jmin_ref": mp_ref,
                        "MP_rel_diff": mp_rel,
                        "PI": pi,
                        "PI_ref": pi_ref,
                        "PI_rel_diff": pi_rel,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    # Summarize worst-case relative differences for each dt (excluding reference)
    lines = []
    lines.append(f"dt validation subset size: {len(subset_ratios)}×{len(subset_ratios)} = {len(subset_ratios)**2} points")
    lines.append(f"Reference dt: {dt_ref} s")
    for dt in dts_sorted:
        sub = df[df["dt_s"] == dt]
        # max absolute relative diff
        mp_max = float(np.nanmax(np.abs(sub["MP_rel_diff"].to_numpy(dtype=float))))
        pi_max = float(np.nanmax(np.abs(sub["PI_rel_diff"].to_numpy(dtype=float))))
        if dt == dt_ref:
            lines.append(f"dt={dt:.6f} s (reference)")
        else:
            lines.append(f"dt={dt:.6f} s: max |ΔMP|/MP_ref = {100.0*mp_max:.4f}%, max |ΔPI|/PI_ref = {100.0*pi_max:.4f}%")

    summary = "\n".join(lines) + "\n"
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(summary)

    return df, summary


def run_full_sweep(
    vent: VentSettings,
    C1: float,
    R1: float,
    ratios: np.ndarray,
    out_csv: str = "sweep_PI_MP.csv",
    out_txt: str = "sweep_summary.txt",
) -> tuple[pd.DataFrame, str]:
    rows = []

    for C2r in ratios:
        for R2r in ratios:
            c1 = Compartment(C=C1, R=R1)
            c2 = Compartment(C=C1 * float(C2r), R=R1 * float(R2r))

            res = simulate_breath_two_compartments(c1, c2, vent=vent, return_time_series=False)

            rows.append(
                {
                    "C2_over_C1": float(C2r),
                    "R2_over_R1": float(R2r),
                    "PI": float(res["PI"]),
                    "E1_J": float(res["E1_J"]),
                    "E2_J": float(res["E2_J"]),
                    "Etotal_J": float(res["Etotal_J"]),
                    "MPtotal_Jmin": float(res["MPtotal_Jmin"]),
                    "check_insp_flow_residual_max": float(res["check_insp_flow_residual_max"]),
                    "check_insp_flow_residual_rms": float(res["check_insp_flow_residual_rms"]),
                    "check_insp_flow_residual_relmax": float(res["check_insp_flow_residual_relmax"]),
                    "check_insp_paw_consistency_max": float(res["check_insp_paw_consistency_max"]),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    # Matching analysis: MP within ±5% AND ΔPI > 0.4, count unique grid points involved
    MP = df["MPtotal_Jmin"].to_numpy(dtype=float)
    PI = df["PI"].to_numpy(dtype=float)

    order = np.argsort(MP)
    MP_s = MP[order]
    PI_s = PI[order]

    pairs = 0
    involved = set()

    for i in range(len(MP_s)):
        mp_i = MP_s[i]
        lo = mp_i * 0.95
        hi = mp_i * 1.05
        j0 = np.searchsorted(MP_s, lo, side="left")
        j1 = np.searchsorted(MP_s, hi, side="right")

        for j in range(max(i + 1, j0), j1):
            if abs(PI_s[j] - PI_s[i]) > 0.4:
                pairs += 1
                involved.add(int(order[i]))
                involved.add(int(order[j]))

    unique_grid_points = len(involved)

    summary = (
        f"Total grid points: {len(df)} (61×61)\n"
        f"Matched pairs (±5% MPtotal and ΔPI>0.4): {pairs}\n"
        f"Unique grid points involved: {unique_grid_points}\n"
        f"Fraction of sweep: {100.0*unique_grid_points/len(df):.2f}%\n"
        f"Check max residual (max over sweep): {df['check_insp_flow_residual_max'].max():.3e} L/s\n"
        f"Check max Paw inconsistency (max over sweep): {df['check_insp_paw_consistency_max'].max():.3e} cmH2O\n"
    )
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(summary)

    return df, summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run sweep and (optionally) dt validation.")
    p.add_argument("--validate-dt", action="store_true", help="Force-run time-step sensitivity check on a representative subset (even if cached).")
    p.add_argument("--skip-dt-validation", action="store_true", help="Skip the automatic time-step validation step.")
    p.add_argument("--no-sweep", action="store_true", help="Skip the full 61×61 sweep (useful with --validate-dt).")
    p.add_argument("--dt", type=float, default=0.001, help="Time step for the full sweep (seconds). Default: 0.001")
    p.add_argument(
        "--dt-vals",
        type=float,
        nargs="+",
        default=[0.001, 0.0005, 0.00025],
        help="dt values for validation (seconds). Smallest is reference. Default: 0.001 0.0005 0.00025",
    )
    return p.parse_args()


def main():
    args = parse_args()

    # Baseline (manuscript)
    VT = 0.45
    Ti = 1.0
    RR = 18.0
    PEEP = 8.0
    C1 = 0.04
    R1 = 8.0

    # --- Automatic dt validation (recommended for reproducibility) ---
    subset_ratios = [0.25, 0.5, 1.0, 2.0, 4.0]
    _maybe_run_dt_validation(
        VT=VT,
        Ti=Ti,
        RR=RR,
        PEEP=PEEP,
        C1=C1,
        R1=R1,
        dts=list(args.dt_vals),
        subset_ratios=subset_ratios,
        force=bool(args.validate_dt),
        skip=bool(args.skip_dt_validation),
    )



    if not args.no_sweep:
        vent = VentSettings(VT=VT, Ti=Ti, RR=RR, PEEP=PEEP, dt=float(args.dt))
        ratios = np.linspace(0.25, 4.0, 61)
        _, sweep_summary = run_full_sweep(vent=vent, C1=C1, R1=R1, ratios=ratios)
        print(sweep_summary.strip())
        print("Saved: sweep_PI_MP.csv and sweep_summary.txt")


if __name__ == "__main__":
    main()
