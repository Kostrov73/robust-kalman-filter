
from pathlib import Path
import json
import sys
import hashlib

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_dataset
from src.preprocessing import (
    split_profile_ids,
    profile_to_arrays
)
from src.thermal_model import ThermalModel
from src.noise_generator import (
    contaminate_measurements
)
from src.robust_kalman import (
    huber_robust_kalman
)
from src.metrics import calculate_metrics


def stable_id_seed(profile_id):
    digest = hashlib.sha256(
        str(profile_id).encode("utf-8")
    ).digest()

    return int.from_bytes(
        digest[:4],
        byteorder="little"
    )


def run():

    config = json.loads(
        (PROJECT_ROOT / "config.json").read_text(
            encoding="utf-8"
        )
    )

    df = load_dataset(config)

    profiles = profile_to_arrays(df)

    split = config["split"]

    train_ids, val_ids, _ = split_profile_ids(
        profiles.keys(),
        split["train"],
        split["validation"],
        split["test"],
        split["random_seed"]
    )

    train = {
        k: v for k, v in profiles.items()
        if k in train_ids
    }

    validation = {
        k: v for k, v in profiles.items()
        if k in val_ids
    }

    fcfg = config["filter"]
    ecfg = config["experiment"]

    model = ThermalModel.fit(
        train,
        fcfg["q_floor"],
        fcfg["r_to_q_ratio"]
    )

    rows = []

    for delta in config["sensitivity"]["deltas"]:

        for profile_id, p in validation.items():

            reference = p["temperature"]

            diffs = np.diff(reference)

            scale = (
                np.median(
                    np.abs(
                        diffs - np.median(diffs)
                    )
                ) * 1.4826
                if len(diffs)
                else 1.0
            )

            if (
                not np.isfinite(scale)
                or scale < 1e-9
            ):
                scale = max(
                    float(np.std(reference)) * 0.01,
                    1e-3
                )

            sigma = max(
                scale * ecfg["ordinary_noise_scale"],
                1e-6
            )

            seed = (
                int(ecfg["random_seed"])
                + stable_id_seed(profile_id)
            )

            rng = np.random.default_rng(seed)

            measurements, _ = contaminate_measurements(
                reference,
                sigma,
                0.10,
                "impulsive",
                rng,
                ecfg
            )

            estimate, _, weights, runtime = (
                huber_robust_kalman(
                    measurements,
                    p["coolant"],
                    p["p_proxy"],
                    model,
                    delta,
                    fcfg["initial_covariance"]
                )
            )

            rows.append({
                "profile_id": profile_id,
                "delta": delta,
                "runtime_sec": runtime,
                "mean_huber_weight": float(
                    np.mean(weights)
                ),
                **calculate_metrics(
                    reference,
                    estimate
                )
            })

    results_dir = PROJECT_ROOT / "results"

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    frame = pd.DataFrame(rows)

    frame.to_csv(
        results_dir / "sensitivity_delta.csv",
        index=False
    )

    summary = frame.groupby(
        "delta",
        as_index=False
    ).mean(numeric_only=True)

    summary.to_csv(
        results_dir / "sensitivity_delta_summary.csv",
        index=False
    )

    print(
        "Анализ чувствительности завершён."
    )


if __name__ == "__main__":
    run()
