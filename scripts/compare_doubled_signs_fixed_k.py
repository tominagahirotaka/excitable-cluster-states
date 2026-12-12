#!/usr/bin/env python3
"""Test whether the positive/negative auxiliary-coordinate branches are one orbit.

At each prescribed K, independently correct a doubled periodic orbit from the
saved positive- and negative-coordinate seeds.  Compare the two corrected
solutions after (i) advancing to the second upward X1=0 crossing, (ii) allowing
the only nontrivial population-preserving permutation (exchange of the two
33-element clusters), and (iii) comparing the complete time-shifted orbit.

The calculation does not infer identity from equal periods alone.  It saves the
corrected states, crossing time, full-cycle samples, precision comparison, and
source hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp

from three_cluster_stability import ROOT, ThreeOrbit


DEFAULT_K = (-0.1813, -0.182, -0.184, -0.187)
POSITIVE = ROOT / "analysis/three_doubled_branch/confirmed_sign1_tol2e-12"
NEGATIVE = ROOT / "analysis/three_doubled_branch/confirmed_sign-1_tol2e-12"
OUT = ROOT / "analysis/three_doubled_fixed_k_identity"
IDENTITY = np.arange(6)
SWAP_33 = np.array([0, 2, 1, 3, 5, 4])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nearest_seed(folder: Path, target_k: float) -> tuple[int, np.ndarray]:
    rows = json.loads((folder / "results.json").read_text())
    index = min(range(len(rows)), key=lambda i: abs(rows[i]["K"] - target_k))
    return index, np.load(folder / f"point{index:02d}.npz")["w"]


def integrate(model: ThreeOrbit, w: np.ndarray, k: float, rtol: float):
    def upward(_t, z):
        return z[0]

    upward.direction = 1
    upward.terminal = False
    solution = solve_ivp(
        lambda t, z: model.rhs(z, k),
        (0.0, float(w[-1])),
        w[:6],
        method="DOP853",
        rtol=rtol,
        atol=rtol / 100,
        max_step=0.02,
        dense_output=True,
        events=upward,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    interior = [
        float(t)
        for t in solution.t_events[0]
        if 1e-7 < t < float(w[-1]) - 1e-7
    ]
    if len(interior) != 1:
        raise RuntimeError(f"Expected one interior upward crossing, got {interior}")
    return solution, interior[0]


def compare_one(k: float, shooting_rtol: float) -> dict:
    model = ThreeOrbit("C", shooting_rtol)
    pos_index, pos_seed = nearest_seed(POSITIVE, k)
    neg_index, neg_seed = nearest_seed(NEGATIVE, k)
    positive = model.shoot(pos_seed, k)
    negative = model.shoot(neg_seed, k)
    if positive is None or negative is None:
        raise RuntimeError(f"Fixed-K shooting failed at K={k}")

    audit_rtol = shooting_rtol / 10
    pos_flow, shift = integrate(model, positive, k, audit_rtol)
    neg_flow, neg_shift = integrate(model, negative, k, audit_rtol)
    shifted_state = pos_flow.sol(shift)

    section_identity = float(np.max(np.abs(shifted_state - negative[:6])))
    section_swap33 = float(np.max(np.abs(shifted_state - negative[:6][SWAP_33])))
    unshifted_distance = float(np.max(np.abs(positive[:6] - negative[:6])))

    period = float(positive[-1])
    negative_period = float(negative[-1])
    sample_t = np.linspace(0.0, min(period, negative_period), 4001, endpoint=False)
    shifted_t = np.mod(sample_t + shift, period)
    pos_shifted = pos_flow.sol(shifted_t)
    neg_sample = neg_flow.sol(sample_t)
    trajectory_identity = float(np.max(np.abs(pos_shifted - neg_sample)))
    trajectory_identity_rms = float(np.sqrt(np.mean((pos_shifted - neg_sample) ** 2)))
    trajectory_swap33 = float(np.max(np.abs(pos_shifted - neg_sample[SWAP_33])))

    q = np.load(POSITIVE / "critical.npz")["direction"]
    pos_half = pos_flow.sol(period / 2)
    neg_half = neg_flow.sol(negative_period / 2)
    pos_coordinate = float(q @ (pos_half - positive[:6]))
    neg_coordinate = float(q @ (neg_half - negative[:6]))

    pos_return = float(np.max(np.abs(pos_flow.y[:, -1] - positive[:6])))
    neg_return = float(np.max(np.abs(neg_flow.y[:, -1] - negative[:6])))
    period_difference = abs(period - negative_period)
    valid = bool(
        period_difference < 1e-8
        and pos_return < 1e-8
        and neg_return < 1e-8
        and section_identity < 1e-8
        and trajectory_identity < 1e-7
        and section_identity < section_swap33
        and model.rhs(positive[:6], k)[0] > 0
        and model.rhs(negative[:6], k)[0] > 0
    )

    tag = f"K{abs(k):.7f}_rtol{shooting_rtol:g}".replace(".", "p")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT / f"{tag}.npz",
        K=k,
        shooting_rtol=shooting_rtol,
        audit_rtol=audit_rtol,
        positive=positive,
        negative=negative,
        shift=shift,
        negative_interior_crossing=neg_shift,
        sample_t=sample_t,
        positive_shifted=pos_shifted,
        negative_sample=neg_sample,
        positive_auxiliary_coordinate=pos_coordinate,
        negative_auxiliary_coordinate=neg_coordinate,
    )
    return {
        "K": k,
        "shooting_rtol": shooting_rtol,
        "audit_rtol": audit_rtol,
        "positive_seed_index": pos_index,
        "negative_seed_index": neg_index,
        "positive_period": period,
        "negative_period": negative_period,
        "period_difference": period_difference,
        "positive_return_error": pos_return,
        "negative_return_error": neg_return,
        "positive_x1_derivative": float(model.rhs(positive[:6], k)[0]),
        "negative_x1_derivative": float(model.rhs(negative[:6], k)[0]),
        "time_shift_to_negative_section": shift,
        "shift_fraction_of_period": shift / period,
        "unshifted_section_distance_inf": unshifted_distance,
        "shifted_section_distance_inf": section_identity,
        "shifted_section_distance_swap33_inf": section_swap33,
        "shifted_trajectory_distance_inf": trajectory_identity,
        "shifted_trajectory_distance_rms": trajectory_identity_rms,
        "shifted_trajectory_distance_swap33_inf": trajectory_swap33,
        "positive_auxiliary_coordinate": pos_coordinate,
        "negative_auxiliary_coordinate": neg_coordinate,
        "identity_without_cluster_permutation": section_identity < section_swap33,
        "valid_same_orbit": valid,
        "data_file": str((OUT / f"{tag}.npz").relative_to(ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=float, nargs="+", default=list(DEFAULT_K))
    parser.add_argument("--rtol", type=float, nargs="+", default=[2e-10, 2e-12])
    args = parser.parse_args()

    rows = []
    for rtol in args.rtol:
        for k in args.K:
            row = compare_one(k, rtol)
            rows.append(row)
            print(json.dumps(row), flush=True)
    if not all(row["valid_same_orbit"] for row in rows):
        raise RuntimeError("At least one fixed-K identity audit failed")

    precision = []
    if len(args.rtol) > 1:
        for k in args.K:
            same_k = sorted((row for row in rows if row["K"] == k), key=lambda row: row["shooting_rtol"])
            fine, coarse = same_k[0], same_k[-1]
            precision.append(
                {
                    "K": k,
                    "period_difference_between_precisions": abs(fine["positive_period"] - coarse["positive_period"]),
                    "shift_difference_between_precisions": abs(fine["time_shift_to_negative_section"] - coarse["time_shift_to_negative_section"]),
                    "positive_coordinate_difference": abs(fine["positive_auxiliary_coordinate"] - coarse["positive_auxiliary_coordinate"]),
                    "negative_coordinate_difference": abs(fine["negative_auxiliary_coordinate"] - coarse["negative_auxiliary_coordinate"]),
                }
            )

    source_paths = [
        ROOT / "scripts/compare_doubled_signs_fixed_k.py",
        ROOT / "scripts/three_cluster_stability.py",
        ROOT / "scripts/shoot_three_doubled_branch.py",
        POSITIVE / "results.json",
        NEGATIVE / "results.json",
    ]
    summary = {
        "conclusion": "The positive and negative auxiliary-coordinate solutions are two upward-section representations of the same physical doubled periodic orbit.",
        "tested_K": args.K,
        "shooting_tolerances": args.rtol,
        "rows": rows,
        "precision_comparison": precision,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
