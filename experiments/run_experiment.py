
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
from src.kalman_filter import kalman_filter
from src.robust_kalman import huber_robust_kalman
from src.noise_generator import (
    contaminate_measurements
)
from src.metrics import calculate_metrics
from src.plotting import (
    plot_example,
    plot_metric_vs_rate
)


def stable_id_seed(profile_id):
    digest = hashlib.sha256(
        str(profile_id).encode("utf-8")
    ).digest()

    return int.from_bytes(
        digest[:4],
        byteorder="little"
    )


def run(config_path=None):

    config_path = Path(
        config_path or PROJECT_ROOT / "config.json"
    )

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    df = load_dataset(config)

    profiles = profile_to_arrays(df)

    split = config["split"]

    train_ids, val_ids, test_ids = split_profile_ids(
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

    test = {
        k: v for k, v in profiles.items()
        if k in test_ids
    }

    print(
        f"Train: {len(train_ids)}, "
        f"Validation: {len(val_ids)}, "
        f"Test: {len(test_ids)}"
    )

    fcfg = config["filter"]

    model = ThermalModel.fit(
        train,
        q_floor=fcfg["q_floor"],
        r_to_q_ratio=fcfg["r_to_q_ratio"]
    )

    results_dir = PROJECT_ROOT / "results"
    plots_dir = results_dir / "plots"

    plots_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    (results_dir / "model_parameters.json").write_text(
        json.dumps(
            model.to_dict(),
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    ecfg = config["experiment"]

    rows = []
    example_saved = False

    for outlier_type in ecfg["outlier_types"]:

        for rate in ecfg["outlier_rates"]:

            for repetition in range(
                int(ecfg["repetitions"])
            ):

                for profile_id, p in test.items():

                    seed = (
                        int(ecfg["random_seed"])
                        + repetition * 100003
                        + int(rate * 10000)
                        + stable_id_seed(profile_id)
                    )

                    rng = np.random.default_rng(seed)

                    reference = p["temperature"]

                    dtemp = np.diff(reference)

                    scale = (
                        np.median(
                            np.abs(
                                dtemp - np.median(dtemp)
                            )
                        ) * 1.4826
                        if len(dtemp)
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

                    measurement_sigma = max(
                        scale * ecfg["ordinary_noise_scale"],
                        1e-6
                    )

                    measurements, outlier_mask = (
                        contaminate_measurements(
                            reference,
                            measurement_sigma,
                            rate,
                            outlier_type,
                            rng,
                            ecfg
                        )
                    )

                    kf, kf_innov, kf_time = kalman_filter(
                        measurements,
                        p["coolant"],
                        p["p_proxy"],
                        model,
                        fcfg["initial_covariance"]
                    )

                    rkf, rkf_innov, weights, rkf_time = (
                        huber_robust_kalman(
                            measurements,
                            p["coolant"],
                            p["p_proxy"],
                            model,
                            fcfg["delta"],
                            fcfg["initial_covariance"]
                        )
                    )

                    for method, estimate, runtime in [
                        ("KF", kf, kf_time),
                        ("Huber-RKF", rkf, rkf_time)
                    ]:

                        metrics = calculate_metrics(
                            reference,
                            estimate
                        )

                        rows.append({
                            "profile_id": profile_id,
                            "outlier_type": outlier_type,
                            "outlier_rate": rate,
                            "repetition": repetition,
                            "method": method,
                            "runtime_sec": runtime,
                            "outlier_count": int(
                                outlier_mask.sum()
                            ),
                            **metrics
                        })

                    if (
                        not example_saved
                        and rate == 0.10
                    ):

                        plot_example(
                            plots_dir / (
                                f"example_{outlier_type}_"
                                f"{profile_id}.png"
                            ),
                            reference,
                            measurements,
                            kf,
                            rkf,
                            weights,
                            (
                                f"Профиль {profile_id}; "
                                f"{outlier_type}; выбросы=10%"
                            )
                        )

                        example_saved = True

    results = pd.DataFrame(rows)

    results.to_csv(
        results_dir / "metrics_by_run.csv",
        index=False
    )

    summary = results.groupby(
        [
            "outlier_type",
            "outlier_rate",
            "method"
        ],
        as_index=False
    ).agg(
        RMSE=("RMSE", "mean"),
        MAE=("MAE", "mean"),
        MedAE=("MedAE", "mean"),
        P95AE=("P95AE", "mean"),
        MaxAE=("MaxAE", "mean"),
        runtime_sec=("runtime_sec", "mean"),
        n_profile_runs=("profile_id", "count")
    )

    summary_path = (
        results_dir / "metrics_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    plot_metric_vs_rate(
        summary_path,
        plots_dir
    )

    manifest = {
        "train_profile_ids": sorted(train_ids),
        "validation_profile_ids": sorted(val_ids),
        "test_profile_ids": sorted(test_ids),
        "model": model.to_dict(),
        "config": config
    }

    (results_dir / "run_manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(
        f"Эксперимент завершён. "
        f"Результаты: {results_dir}"
    )


if __name__ == "__main__":
    run()
