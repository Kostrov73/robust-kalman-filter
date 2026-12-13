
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
from src.correntropy_kalman import correntropy_kalman
from src.noise_generator import contaminate_measurements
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

    # Разбиение по целым профилям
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

    if "correntropy_h" not in fcfg:
        raise KeyError(
            "В config.json отсутствует параметр "
            "'correntropy_h' в разделе 'filter'."
        )

    correntropy_h = float(fcfg["correntropy_h"])

    if (
        not np.isfinite(correntropy_h)
        or correntropy_h <= 0
    ):
        raise ValueError(
            "filter.correntropy_h должен быть "
            "положительным конечным числом."
        )

    # Обучение тепловой модели только на Train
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

    # Сохраняем по одному примеру для каждого типа шума
    examples_saved = set()

    for outlier_type in ecfg["outlier_types"]:

        for rate in ecfg["outlier_rates"]:

            for repetition in range(
                int(ecfg["repetitions"])
            ):

                for profile_id, p in test.items():

                    # Детерминированный seed для воспроизводимости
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

                    # Одна последовательность измерений
                    # для обоих алгоритмов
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

                    # ---------------------------------
                    # 1. Classical Kalman Filter
                    # ---------------------------------

                    kf, kf_innov, kf_time = kalman_filter(
                        measurements,
                        p["coolant"],
                        p["p_proxy"],
                        model,
                        fcfg["initial_covariance"]
                    )

                    # ---------------------------------
                    # 2. Correntropy-based Kalman Filter
                    # ---------------------------------

                    ckf, ckf_innov, weights, ckf_time = (
                        correntropy_kalman(
                            measurements,
                            p["coolant"],
                            p["p_proxy"],
                            model,
                            h=correntropy_h,
                            initial_covariance=(
                                fcfg["initial_covariance"]
                            )
                        )
                    )

                    # Первый вес соответствует начальной
                    # оценке, а не отдельному обновлению.
                    effective_weights = (
                        weights[1:]
                        if len(weights) > 1
                        else weights
                    )

                    if len(effective_weights) > 0:
                        mean_weight = float(
                            np.mean(effective_weights)
                        )

                        min_weight = float(
                            np.min(effective_weights)
                        )

                        fraction_below_05 = float(
                            np.mean(effective_weights < 0.5)
                        )

                        fraction_below_01 = float(
                            np.mean(effective_weights < 0.1)
                        )
                    else:
                        mean_weight = np.nan
                        min_weight = np.nan
                        fraction_below_05 = np.nan
                        fraction_below_01 = np.nan

                    # ---------------------------------
                    # Сравнение метрик
                    # ---------------------------------

                    methods = [
                        ("KF", kf, kf_time, None),
                        (
                            "Correntropy-KF",
                            ckf,
                            ckf_time,
                            weights
                        )
                    ]

                    for method, estimate, runtime, method_weights in methods:

                        metrics = calculate_metrics(
                            reference,
                            estimate
                        )

                        if method_weights is None:
                            weight_mean = np.nan
                            weight_min = np.nan
                            weight_fraction_below_05 = np.nan
                            weight_fraction_below_01 = np.nan
                        else:
                            weight_mean = mean_weight
                            weight_min = min_weight
                            weight_fraction_below_05 = fraction_below_05
                            weight_fraction_below_01 = fraction_below_01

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
                            "correntropy_h": correntropy_h,
                            "mean_weight": weight_mean,
                            "min_weight": weight_min,
                            "fraction_weight_below_0_5": (
                                weight_fraction_below_05
                            ),
                            "fraction_weight_below_0_1": (
                                weight_fraction_below_01
                            ),
                            **metrics
                        })

                    # ---------------------------------
                    # Графики примеров
                    # ---------------------------------

                    if (
                        np.isclose(float(rate), 0.10)
                        and outlier_type not in examples_saved
                    ):

                        plot_example(
                            plots_dir / (
                                f"example_{outlier_type}_"
                                f"{profile_id}.png"
                            ),
                            reference,
                            measurements,
                            kf,
                            ckf,
                            weights,
                            (
                                f"Профиль {profile_id}; "
                                f"{outlier_type}; выбросы=10%; "
                                f"h={correntropy_h}"
                            )
                        )

                        examples_saved.add(outlier_type)

    # ---------------------------------
    # Сохранение результатов
    # ---------------------------------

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
        mean_weight=("mean_weight", "mean"),
        mean_min_weight=("min_weight", "mean"),
        fraction_weight_below_0_5=(
            "fraction_weight_below_0_5",
            "mean"
        ),
        fraction_weight_below_0_1=(
            "fraction_weight_below_0_1",
            "mean"
        ),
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

    # ---------------------------------
    # Манифест эксперимента
    # ---------------------------------

    manifest = {
        "train_profile_ids": sorted(train_ids),
        "validation_profile_ids": sorted(val_ids),
        "test_profile_ids": sorted(test_ids),
        "model": model.to_dict(),
        "algorithm_comparison": [
            "KF",
            "Correntropy-KF"
        ],
        "correntropy_h": correntropy_h,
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
        "Эксперимент завершён. "
        f"Результаты: {results_dir}"
    )


if __name__ == "__main__":
    run()
