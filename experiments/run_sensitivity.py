from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_dataset
from src.preprocessing import split_profile_ids, profile_to_arrays
from src.thermal_model import ThermalModel
from src.kalman_filter import kalman_filter
from src.correntropy_kalman import correntropy_kalman
from src.noise_generator import contaminate_measurements
from src.metrics import calculate_metrics


def stable_id_seed(value):
    digest = hashlib.sha256(
        str(value).encode("utf-8")
    ).digest()

    return int.from_bytes(digest[:4], byteorder="little")


def estimate_measurement_sigma(reference, ordinary_noise_scale):
    """
    Эвристическая оценка масштаба искусственного измерительного шума.
    Это не независимая оценка физического шума датчика.
    """
    diffs = np.diff(reference)

    scale = (
        np.median(np.abs(diffs - np.median(diffs))) * 1.4826
        if len(diffs)
        else 1.0
    )

    if not np.isfinite(scale) or scale < 1e-9:
        scale = max(float(np.std(reference)) * 0.01, 1e-3)

    return max(scale * ordinary_noise_scale, 1e-6)


def get_normalized_innovations(
    measurements,
    coolant,
    p_proxy,
    model,
    initial_covariance=10.0,
    initial_estimate=None
):
    """
    Нормированные инновации обычного KF:
        u_k = |z_k - x_pred| / sqrt(P_pred + R)

    Расчёт повторяет прогноз и коррекцию kalman_filter.
    """
    z = np.asarray(measurements, dtype=float)
    coolant = np.asarray(coolant, dtype=float)
    p_proxy = np.asarray(p_proxy, dtype=float)

    if not (z.ndim == coolant.ndim == p_proxy.ndim == 1):
        raise ValueError("Все входные массивы должны быть одномерными.")

    if not (len(z) == len(coolant) == len(p_proxy)):
        raise ValueError("Размеры входных массивов не совпадают.")

    if len(z) < 2:
        return np.array([], dtype=float)

    x = float(z[0] if initial_estimate is None else initial_estimate)
    P = float(initial_covariance)

    normalized = np.empty(len(z) - 1, dtype=float)

    for k in range(1, len(z)):
        x_pred = model.predict(
            x,
            coolant[k - 1],
            p_proxy[k - 1]
        )

        P_pred = max(float(model.a ** 2 * P + model.q), 0.0)
        innovation = z[k] - x_pred
        S = P_pred + model.r

        if not np.isfinite(S) or S <= 0:
            raise ValueError("Некорректная дисперсия инновации.")

        normalized[k - 1] = abs(innovation) / np.sqrt(S)

        K = P_pred / S
        x = x_pred + K * innovation
        P = max((1.0 - K) * P_pred, 0.0)

    return normalized


def summarize_values(values, prefix):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    names = ("mean", "median", "p75", "p90", "p95")
    if len(values) == 0:
        return {f"{prefix}_{name}": np.nan for name in names}

    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p75": float(np.percentile(values, 75)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
        f"{prefix}_p95": float(np.percentile(values, 95))
    }


def run():
    # ---------------------------------------------------------
    # Загрузка конфигурации и данных
    # ---------------------------------------------------------
    config_path = PROJECT_ROOT / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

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

    train = {k: v for k, v in profiles.items() if k in train_ids}
    validation = {k: v for k, v in profiles.items() if k in val_ids}

    if not train:
        raise ValueError("После разбиения не осталось Train-профилей.")
    if not validation:
        raise ValueError("После разбиения не осталось Validation-профилей.")

    fcfg = config["filter"]
    ecfg = config["experiment"]
    scfg = config["sensitivity"]

    # ---------------------------------------------------------
    # Параметры sensitivity analysis
    # ---------------------------------------------------------
    h_values = [float(value) for value in scfg["h_values"]]

    if not h_values:
        raise ValueError("Список sensitivity.h_values пуст.")

    if any(not np.isfinite(h) or h <= 0 for h in h_values):
        raise ValueError("Все значения h должны быть положительными и конечными.")

    if len(set(h_values)) != len(h_values):
        raise ValueError("В sensitivity.h_values есть повторяющиеся значения.")

    outlier_types = scfg.get("outlier_types", ["impulsive"])
    outlier_rates = [
        float(rate)
        for rate in scfg.get("outlier_rates", [0.10])
    ]
    repetitions = int(scfg.get("repetitions", 1))

    if not outlier_types:
        raise ValueError("Список sensitivity.outlier_types пуст.")
    if not outlier_rates:
        raise ValueError("Список sensitivity.outlier_rates пуст.")
    if repetitions < 1:
        raise ValueError("Число repetitions должно быть не меньше 1.")
    if any(
        not np.isfinite(rate) or rate < 0 or rate > 1
        for rate in outlier_rates
    ):
        raise ValueError("Доли выбросов должны находиться в диапазоне [0, 1].")

    print("Параметры анализа чувствительности:")
    print(f"h values: {h_values}")
    print(f"Типы шума: {outlier_types}")
    print(f"Доли выбросов: {outlier_rates}")
    print(f"Повторения: {repetitions}")
    print(f"Train profiles: {len(train)}")
    print(f"Validation profiles: {len(validation)}")

    # ---------------------------------------------------------
    # Обучение тепловой модели только на Train
    # ---------------------------------------------------------
    model = ThermalModel.fit(
        train,
        q_floor=fcfg["q_floor"],
        r_to_q_ratio=fcfg["r_to_q_ratio"]
    )

    print("Параметры тепловой модели:")
    print(model.to_dict())

    rows = []
    diagnostic_rows = []

    # Проверка предельного режима. При очень большом h correntropy
    # должен практически совпадать с обычным KF.
    equivalence_h = float(scfg.get("equivalence_h", 1e6))
    equivalence_tolerance = float(
        scfg.get("equivalence_tolerance", 1e-8)
    )

    if not np.isfinite(equivalence_h) or equivalence_h <= 0:
        raise ValueError("equivalence_h должен быть положительным.")
    if not np.isfinite(equivalence_tolerance) or equivalence_tolerance <= 0:
        raise ValueError("equivalence_tolerance должен быть положительным.")

    # ---------------------------------------------------------
    # Эксперименты на Validation
    # ---------------------------------------------------------
    for outlier_type in outlier_types:
        for rate in outlier_rates:
            for repetition in range(repetitions):
                for profile_id, p in validation.items():

                    reference = np.asarray(p["temperature"], dtype=float)
                    coolant = np.asarray(p["coolant"], dtype=float)
                    p_proxy = np.asarray(p["p_proxy"], dtype=float)

                    measurement_sigma = estimate_measurement_sigma(
                        reference,
                        ecfg["ordinary_noise_scale"]
                    )

                    # Seed не зависит от h: все значения h получают
                    # одну и ту же загрязнённую последовательность.
                    seed = (
                        int(ecfg["random_seed"])
                        + repetition * 100003
                        + int(round(rate * 10000))
                        + stable_id_seed(f"{profile_id}|{outlier_type}")
                    )
                    rng = np.random.default_rng(seed)

                    measurements, outlier_mask = contaminate_measurements(
                        reference,
                        measurement_sigma,
                        rate,
                        outlier_type,
                        rng,
                        ecfg
                    )

                    # -------------------------------------------------
                    # 1. Обычный KF
                    # -------------------------------------------------
                    kf, kf_innov, kf_time = kalman_filter(
                        measurements,
                        coolant,
                        p_proxy,
                        model,
                        fcfg["initial_covariance"]
                    )

                    kf_metrics = calculate_metrics(reference, kf)

                    rows.append({
                        "profile_id": profile_id,
                        "outlier_type": outlier_type,
                        "outlier_rate": rate,
                        "repetition": repetition,
                        "method": "KF",
                        "h": np.nan,
                        "runtime_sec": kf_time,
                        "outlier_count": int(outlier_mask.sum()),
                        "mean_weight": np.nan,
                        "median_weight": np.nan,
                        "min_weight": np.nan,
                        "p05_weight": np.nan,
                        "p95_weight": np.nan,
                        "fraction_weight_below_0_5": np.nan,
                        "fraction_weight_below_0_1": np.nan,
                        **kf_metrics
                    })

                    # -------------------------------------------------
                    # 2. Диагностика нормированных инноваций KF
                    # -------------------------------------------------
                    normalized_innovations = get_normalized_innovations(
                        measurements,
                        coolant,
                        p_proxy,
                        model,
                        initial_covariance=fcfg["initial_covariance"]
                    )

                    innovation_summary = summarize_values(
                        normalized_innovations,
                        "normalized_innovation"
                    )

                    # -------------------------------------------------
                    # 3. Проверка эквивалентности при большом h
                    # -------------------------------------------------
                    large_h_estimate, _, large_h_weights, _ = (
                        correntropy_kalman(
                            measurements,
                            coolant,
                            p_proxy,
                            model,
                            h=equivalence_h,
                            initial_covariance=fcfg["initial_covariance"]
                        )
                    )

                    estimate_difference = float(
                        np.max(np.abs(large_h_estimate - kf))
                    )

                    if len(large_h_weights) > 1:
                        weight_difference = float(
                            np.max(np.abs(large_h_weights[1:] - 1.0))
                        )
                    else:
                        weight_difference = 0.0

                    equivalence_passed = (
                        estimate_difference <= equivalence_tolerance
                    )

                    diagnostic_rows.append({
                        "profile_id": profile_id,
                        "outlier_type": outlier_type,
                        "outlier_rate": rate,
                        "repetition": repetition,
                        "equivalence_h": equivalence_h,
                        "equivalence_tolerance": equivalence_tolerance,
                        "large_h_max_estimate_difference": estimate_difference,
                        "large_h_max_weight_difference": weight_difference,
                        "equivalence_passed": equivalence_passed,
                        **innovation_summary
                    })

                    # -------------------------------------------------
                    # 4. Correntropy-KF для всех h
                    # -------------------------------------------------
                    for h in h_values:
                        estimate, innovations, weights, runtime = (
                            correntropy_kalman(
                                measurements,
                                coolant,
                                p_proxy,
                                model,
                                h=h,
                                initial_covariance=fcfg["initial_covariance"]
                            )
                        )

                        # Первый элемент weights соответствует первой
                        # оценке, которая инициализируется z[0].
                        effective_weights = (
                            weights[1:] if len(weights) > 1 else weights
                        )

                        if len(effective_weights) > 0:
                            mean_weight = float(np.mean(effective_weights))
                            median_weight = float(np.median(effective_weights))
                            min_weight = float(np.min(effective_weights))
                            p05_weight = float(
                                np.percentile(effective_weights, 5)
                            )
                            p95_weight = float(
                                np.percentile(effective_weights, 95)
                            )
                            fraction_below_05 = float(
                                np.mean(effective_weights < 0.5)
                            )
                            fraction_below_01 = float(
                                np.mean(effective_weights < 0.1)
                            )
                        else:
                            mean_weight = np.nan
                            median_weight = np.nan
                            min_weight = np.nan
                            p05_weight = np.nan
                            p95_weight = np.nan
                            fraction_below_05 = np.nan
                            fraction_below_01 = np.nan

                        metrics = calculate_metrics(reference, estimate)

                        rows.append({
                            "profile_id": profile_id,
                            "outlier_type": outlier_type,
                            "outlier_rate": rate,
                            "repetition": repetition,
                            "method": "Correntropy-KF",
                            "h": h,
                            "runtime_sec": runtime,
                            "outlier_count": int(outlier_mask.sum()),
                            "mean_weight": mean_weight,
                            "median_weight": median_weight,
                            "min_weight": min_weight,
                            "p05_weight": p05_weight,
                            "p95_weight": p95_weight,
                            "fraction_weight_below_0_5": fraction_below_05,
                            "fraction_weight_below_0_1": fraction_below_01,
                            **metrics
                        })

    # ---------------------------------------------------------
    # Сохранение результатов
    # ---------------------------------------------------------
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(
        results_dir / "sensitivity_h.csv",
        index=False
    )

    summary = frame.groupby(
        ["outlier_type", "outlier_rate", "method", "h"],
        as_index=False,
        dropna=False
    ).agg(
        RMSE=("RMSE", "mean"),
        MAE=("MAE", "mean"),
        MedAE=("MedAE", "mean"),
        P95AE=("P95AE", "mean"),
        MaxAE=("MaxAE", "mean"),
        runtime_sec=("runtime_sec", "mean"),
        mean_weight=("mean_weight", "mean"),
        median_weight=("median_weight", "mean"),
        min_weight=("min_weight", "mean"),
        p05_weight=("p05_weight", "mean"),
        p95_weight=("p95_weight", "mean"),
        fraction_weight_below_0_5=("fraction_weight_below_0_5", "mean"),
        fraction_weight_below_0_1=("fraction_weight_below_0_1", "mean"),
        n_profile_runs=("profile_id", "count")
    )

    summary.to_csv(
        results_dir / "sensitivity_h_summary.csv",
        index=False
    )

    diagnostics = pd.DataFrame(diagnostic_rows)
    diagnostics.to_csv(
        results_dir / "sensitivity_diagnostics.csv",
        index=False
    )

    diagnostic_summary = diagnostics.groupby(
        ["outlier_type", "outlier_rate"],
        as_index=False
    ).agg(
        normalized_innovation_mean=("normalized_innovation_mean", "mean"),
        normalized_innovation_median=("normalized_innovation_median", "mean"),
        normalized_innovation_p75=("normalized_innovation_p75", "mean"),
        normalized_innovation_p90=("normalized_innovation_p90", "mean"),
        normalized_innovation_p95=("normalized_innovation_p95", "mean"),
        large_h_max_estimate_difference=(
            "large_h_max_estimate_difference", "max"
        ),
        large_h_max_weight_difference=(
            "large_h_max_weight_difference", "max"
        ),
        equivalence_passed=("equivalence_passed", "all"),
        n_profile_runs=("profile_id", "count")
    )

    diagnostic_summary.to_csv(
        results_dir / "sensitivity_diagnostics_summary.csv",
        index=False
    )

    print("\nАнализ чувствительности завершён.")
    print(f"Результаты сохранены в: {results_dir}")
    print(
        "Проверка эквивалентности при "
        f"h={equivalence_h:g}: "
        f"{'пройдена' if diagnostics['equivalence_passed'].all() else 'НЕ ПРОЙДЕНА'}"
    )
    print("Созданы файлы:")
    print("  sensitivity_h.csv")
    print("  sensitivity_h_summary.csv")
    print("  sensitivity_diagnostics.csv")
    print("  sensitivity_diagnostics_summary.csv")


if __name__ == "__main__":
    run()
