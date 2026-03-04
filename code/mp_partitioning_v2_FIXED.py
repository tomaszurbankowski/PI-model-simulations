#!/usr/bin/env python3
"""
mp_partitioning_v2.py

Two-compartment parallel linear RC model under VCV (square inspiratory flow).
Computes inspiratory (above-PEEP) compartmental energy partitioning, global MP,
and numerical-consistency checks (parallel flow constraint and Paw consistency).

Units:
- Pressure: cmH2O
- Flow:     L/s
- Volume:   L
- Resistance: cmH2O*s/L
- Compliance: L/cmH2O
Energy conversion: 1 cmH2O*L = 0.098 J
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np


CMH2O_L_TO_J = 0.098  # J per (cmH2O*L)


@dataclass(frozen=True)
class VentSettings:
    VT: float = 0.45        # L
    Ti: float = 1.0         # s
    RR: float = 18.0        # /min
    PEEP: float = 8.0       # cmH2O
    dt: float = 0.001       # s


@dataclass(frozen=True)
class Compartment:
    C: float  # L/cmH2O
    R: float  # cmH2O*s/L


def simulate_breath_two_compartments(
    comp1: Compartment,
    comp2: Compartment,
    vent: VentSettings = VentSettings(),
    return_time_series: bool = False,
) -> Dict[str, Any]:
    """
    Simulate a single breathing cycle (one period = 60/RR) with:
      - Inspiration: prescribed Ftot(t)=VT/Ti (square flow), shared Paw solved in closed form.
      - Expiration: Paw clamped to PEEP, passive emptying (no imposed Ftot=0 constraint).

    Returns a dict with scalar metrics and (optionally) time-series arrays.
    """
    if vent.dt <= 0:
        raise ValueError("dt must be > 0")
    if vent.Ti <= 0 or vent.RR <= 0:
        raise ValueError("Ti and RR must be > 0")
    if comp1.C <= 0 or comp2.C <= 0 or comp1.R <= 0 or comp2.R <= 0:
        raise ValueError("All C and R must be > 0")

    T = 60.0 / vent.RR
    n = int(np.round(T / vent.dt)) + 1
    n_insp = int(np.round(vent.Ti / vent.dt)) + 1
    n_insp = min(n_insp, n)

    t = np.linspace(0.0, (n - 1) * vent.dt, n)
    Ftot = np.zeros(n, dtype=float)
    Ftot[:n_insp] = vent.VT / vent.Ti  # square flow during inspiration

    Paw = np.full(n, vent.PEEP, dtype=float)
    V1 = np.zeros(n, dtype=float)  # referenced to EEV at PEEP
    V2 = np.zeros(n, dtype=float)
    F1 = np.zeros(n, dtype=float)
    F2 = np.zeros(n, dtype=float)

    # Numerical checks (inspiration only, k>=1)
    flow_residual = []
    paw_consistency = []

    denom = (1.0 / comp1.R) + (1.0 / comp2.R)

    for k in range(1, n):
        if k < n_insp:
            # Closed-form Paw given VCV Ftot and current volumes (k-1)
            numer = Ftot[k] + (V1[k - 1] / (comp1.C * comp1.R)) + (V2[k - 1] / (comp2.C * comp2.R))
            Paw_k = vent.PEEP + numer / denom

            # Compartment flows from pressure-balance in each branch
            F1_k = (Paw_k - vent.PEEP - V1[k - 1] / comp1.C) / comp1.R
            F2_k = (Paw_k - vent.PEEP - V2[k - 1] / comp2.C) / comp2.R

            # State update (forward Euler)
            V1[k] = V1[k - 1] + F1_k * vent.dt
            V2[k] = V2[k - 1] + F2_k * vent.dt

            Paw[k] = Paw_k
            F1[k] = F1_k
            F2[k] = F2_k

            # Checks
            r = (F1_k + F2_k) - Ftot[k]
            flow_residual.append(r)

            # Paw reconstructed from each branch equation
            paw1 = vent.PEEP + (V1[k - 1] / comp1.C) + (comp1.R * F1_k)
            paw2 = vent.PEEP + (V2[k - 1] / comp2.C) + (comp2.R * F2_k)
            paw_consistency.append(max(abs(Paw_k - paw1), abs(Paw_k - paw2)))

        else:
            # Expiration: Paw clamped to PEEP, passive emptying; no constraint on total flow at each dt
            Paw_k = vent.PEEP
            F1_k = -V1[k - 1] / (comp1.C * comp1.R)
            F2_k = -V2[k - 1] / (comp2.C * comp2.R)

            V1[k] = V1[k - 1] + F1_k * vent.dt
            V2[k] = V2[k - 1] + F2_k * vent.dt

            Paw[k] = Paw_k
            F1[k] = F1_k
            F2[k] = F2_k

    # Energies over inspiration only (incremental above PEEP)
    insp_slice = slice(0, n_insp)
    dP = Paw[insp_slice] - vent.PEEP
    E1_cmh2oL = np.trapz(dP * F1[insp_slice], dx=vent.dt)
    E2_cmh2oL = np.trapz(dP * F2[insp_slice], dx=vent.dt)

    E1_J = E1_cmh2oL * CMH2O_L_TO_J
    E2_J = E2_cmh2oL * CMH2O_L_TO_J
    Etotal_J = E1_J + E2_J
    MPtotal_Jmin = Etotal_J * vent.RR

    # Partition index (PI): numerator is the energy delivered to the more-compliant compartment.
    # Tie-break (C1 == C2): choose compartment 1 by convention to keep PI deterministic.
    if abs(comp1.C - comp2.C) < 1e-15:
        Emore = E1_J
    else:
        Emore = E1_J if comp1.C > comp2.C else E2_J
    PI = Emore / Etotal_J if Etotal_J > 0 else np.nan

    # Checks summary
    flow_residual = np.asarray(flow_residual, dtype=float)
    paw_consistency = np.asarray(paw_consistency, dtype=float)

    if flow_residual.size > 0:
        fr_max = float(np.max(np.abs(flow_residual)))
        fr_rms = float(np.sqrt(np.mean(flow_residual**2)))
        fr_relmax = float(fr_max / max(1e-15, float(np.max(np.abs(Ftot[insp_slice])))))
    else:
        fr_max, fr_rms, fr_relmax = float("nan"), float("nan"), float("nan")

    if paw_consistency.size > 0:
        paw_max = float(np.max(paw_consistency))
    else:
        paw_max = float("nan")

    out: Dict[str, Any] = {
        "PI": float(PI),
        "E1_J": float(E1_J),
        "E2_J": float(E2_J),
        "Etotal_J": float(Etotal_J),
        "MPtotal_Jmin": float(MPtotal_Jmin),
        "check_insp_flow_residual_max": fr_max,
        "check_insp_flow_residual_rms": fr_rms,
        "check_insp_flow_residual_relmax": fr_relmax,
        "check_insp_paw_consistency_max": paw_max,
    }

    if return_time_series:
        out.update({
            "t": t,
            "Paw": Paw,
            "Ftot": Ftot,
            "F1": F1,
            "F2": F2,
            "V1": V1,
            "V2": V2,
            "n_insp": int(n_insp),
        })

    return out


if __name__ == "__main__":
    # Quick self-test with baseline mechanics from the manuscript
    vent = VentSettings(VT=0.45, Ti=1.0, RR=18.0, PEEP=8.0, dt=0.001)
    c1 = Compartment(C=0.04, R=8.0)
    # Example heterogeneous case
    c2 = Compartment(C=0.04 * 2.0, R=8.0 * 0.5)

    res = simulate_breath_two_compartments(c1, c2, vent=vent, return_time_series=False)
    print("PI:", res["PI"])
    print("MPtotal (J/min):", res["MPtotal_Jmin"])
    print("max|F1+F2-Ftot| (L/s):", res["check_insp_flow_residual_max"])
    print("rel max residual:", res["check_insp_flow_residual_relmax"])
    print("max Paw inconsistency (cmH2O):", res["check_insp_paw_consistency_max"])
