"""Запуск сравнения KF и Correntropy-KF на синтетических данных.

Запуск из корня проекта:
    python experiments/run_synthetic.py

Скрипт использует существующие реализации:
    src/kalman_filter.py
    src/correntropy_kalman.py

Синтетическая модель намеренно имеет тот же интерфейс predict/a/q/r,
который ожидают фильтры проекта. Коэффициенты генератора и фильтра
совпадают, поэтому эксперимент проверяет обработку измерительного шума,
а не ошибку спецификации динамической модели.
"""

from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.synthetic_data import generate_sample

try:
    from src.kalman_filter import kalman_filter
    from src.correntropy_kalman import correntropy_kalman
except ImportError as exc:
    raise ImportError(
        "Не удалось импортировать фильтры. Убедитесь, что скрипт находится "
        "в experiments/, а модули src/kalman_filter.py и "
        "src/correntropy_kalman.py существуют."
    ) from exc


class SyntheticThermalModel:
    """Минимальная модель с интерфейсом ThermalModel проекта."""

    def __init__(self, a, b, c, d, q, r):
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)
        self.d = float(d)
        self.q = float(q)
        self.r = float(r)

    def predict(self, estimate, coolant, p_proxy):
        return (
            self.a * estimate
            + self.b * coolant
            + self.c * p_proxy
            + self.d
        )

    def to_dict(self):
        return {
            "a": self.a, "b": self.b, "c": self.c,
            "d": self.d, "q": self.q, "r": self.r,
        }


def calculate_metrics(reference, estimate):
    error = np.asarray(estimate, dtype=float) - np.asarray(reference, dtype=float)
    absolute = np.abs(error)
    return {
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(absolute)),
        "MedAE": float(np.median(absolute)),
        "P95AE": float(np.percentile(absolute, 95)),
        "MaxAE": float(np.max(absolute)),
    }


def stable_seed(base, outlier_type, rate, repetition):
    # Не используем hash(), поскольку его результат может меняться между процессами.
    type_code = sum((i + 1) * ord(ch) for i, ch in enumerate(outlier_type))
    return int(base + type_code * 1009 + round(rate * 100000) * 31 + repetition * 100003)


def run():
    config_path = PROJECT_ROOT / "config" / "synthetic_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Не найден конфиг: {config_path}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    noise_cfg = cfg["noise"]
    filter_cfg = cfg["filter"]
    experiment_cfg = cfg["experiment"]

    rates = [float(x) for x in experiment_cfg["outlier_rates"]]
    h_values = [float(x) for x in filter_cfg["h_values"]]
    outlier_types = list(experiment_cfg["outlier_types"])
    repetitions = int(experiment_cfg["repetitions"])

    if not rates or not h_values or not outlier_types:
        raise ValueError("Списки outlier_rates, h_values и outlier_types не должны быть пустыми.")
    if repetitions < 1:
        raise ValueError("repetitions должен быть не меньше 1.")
    if any(not 0 <= rate <= 1 for rate in rates):
        raise ValueError("Все outlier_rates должны находиться в диапазоне [0, 1].")
    if any(not np.isfinite(h) or h <= 0 for h in h_values):
        raise ValueError("Все значения h должны быть положительными.")
    if len(set(h_values)) != len(h_values):
        raise ValueError("В h_values обнаружены повторяющиеся значения.")

    # Фильтруем с теми же коэффициентами, которыми был сгенерирован процесс.
    # Q/R задаются отдельно как дисперсии модели фильтра.
    model = SyntheticThermalModel(
        a=model_cfg["a"],
        b=model_cfg["b"],
        c=model_cfg["c"],
        d=model_cfg["d"],
        q=filter_cfg["q"],
        r=filter_cfg["r"],
    )

    print("Синтетический эксперимент")
    print("Параметры модели:", model.to_dict())
    print(f"Длина ряда: {data_cfg['n_steps']}; повторений: {repetitions}")
    print(f"Типы шума: {outlier_types}; доли загрязнения: {rates}")
    print(f"h: {h_values}")

    rows = []
    noise_rows = []
    equivalence_rows = []

    for noise_type in outlier_types:
        for rate in rates:
            for repetition in range(repetitions):
                seed = stable_seed(
                    experiment_cfg["random_seed"],
                    noise_type,
                    rate,
                    repetition,
                )
                sample = generate_sample(
                    n_steps=data_cfg["n_steps"],
                    seed=seed,
                    measurement_sigma=noise_cfg["measurement_sigma"],
                    process_sigma=noise_cfg["process_sigma"],
                    outlier_rate=rate,
                    outlier_type=noise_type,
                    model_parameters={
                        "a": model_cfg["a"],
                        "b": model_cfg["b"],
                        "c": model_cfg["c"],
                        "d": model_cfg["d"],
                        "initial_temperature": data_cfg["initial_temperature"],
                    },
                    impulse_sigma=noise_cfg["impulse_sigma"],
                    gaussian_scale=noise_cfg["gaussian_scale"],
                    student_t_df=noise_cfg["student_t_df"],
                )

                truth = sample.temperature_true
                z = sample.measurements
                coolant = sample.coolant
                p_proxy = sample.p_proxy

                # KF и все значения h получают одну и ту же реализацию z.
                kf_est, _, kf_runtime = kalman_filter(
                    z, coolant, p_proxy, model, filter_cfg["initial_covariance"]
                )
                kf_metrics = calculate_metrics(truth, kf_est)

                rows.append({
                    "noise_type": noise_type,
                    "outlier_rate": rate,
                    "repetition": repetition,
                    "method": "KF",
                    "h": np.nan,
                    "runtime_sec": kf_runtime,
                    "outlier_count": int(sample.outlier_mask.sum()),
                    "actual_outlier_rate": float(sample.outlier_mask.mean()),
                    **kf_metrics,
                })

                # Проверка предельного режима: при большом h correntropy -> KF.
                equivalence_h = float(filter_cfg["equivalence_h"])
                eq_est, _, eq_weights, _ = correntropy_kalman(
                    z, coolant, p_proxy, model,
                    h=equivalence_h,
                    initial_covariance=filter_cfg["initial_covariance"],
                )
                max_diff = float(np.max(np.abs(eq_est - kf_est)))
                equivalence_rows.append({
                    "noise_type": noise_type,
                    "outlier_rate": rate,
                    "repetition": repetition,
                    "equivalence_h": equivalence_h,
                    "max_estimate_difference": max_diff,
                    "max_weight_difference_from_one": (
                        float(np.max(np.abs(eq_weights[1:] - 1.0)))
                        if len(eq_weights) > 1 else 0.0
                    ),
                    "passed": max_diff <= float(filter_cfg["equivalence_tolerance"]),
                })

                # Фактическая сила загрязнения: сравнение ошибок на маске и вне маски.
                abs_error = np.abs(sample.measurement_error)
                clean = abs_error[~sample.outlier_mask]
                contaminated = abs_error[sample.outlier_mask]
                noise_rows.append({
                    "noise_type": noise_type,
                    "outlier_rate": rate,
                    "repetition": repetition,
                    "n_points": len(z),
                    "outlier_count": int(sample.outlier_mask.sum()),
                    "actual_outlier_rate": float(sample.outlier_mask.mean()),
                    "clean_error_std": float(np.std(clean)) if len(clean) else np.nan,
                    "clean_error_p95": float(np.percentile(clean, 95)) if len(clean) else np.nan,
                    "outlier_error_std": float(np.std(contaminated)) if len(contaminated) else np.nan,
                    "outlier_error_p95": float(np.percentile(contaminated, 95)) if len(contaminated) else np.nan,
                    "outlier_error_max": float(np.max(contaminated)) if len(contaminated) else np.nan,
                })

                for h in h_values:
                    estimate, _, weights, runtime = correntropy_kalman(
                        z, coolant, p_proxy, model,
                        h=h,
                        initial_covariance=filter_cfg["initial_covariance"],
                    )
                    metrics = calculate_metrics(truth, estimate)
                    effective_weights = weights[1:] if len(weights) > 1 else weights
                    rows.append({
                        "noise_type": noise_type,
                        "outlier_rate": rate,
                        "repetition": repetition,
                        "method": "Correntropy-KF",
                        "h": h,
                        "runtime_sec": runtime,
                        "outlier_count": int(sample.outlier_mask.sum()),
                        "actual_outlier_rate": float(sample.outlier_mask.mean()),
                        "mean_weight": float(np.mean(effective_weights)) if len(effective_weights) else np.nan,
                        "median_weight": float(np.median(effective_weights)) if len(effective_weights) else np.nan,
                        "fraction_weight_below_0_5": float(np.mean(effective_weights < 0.5)) if len(effective_weights) else np.nan,
                        **metrics,
                    })

    results_dir = PROJECT_ROOT / "results" / "synthetic"
    results_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(results_dir / "synthetic_results.csv", index=False)

    summary = raw.groupby(
        ["noise_type", "outlier_rate", "method", "h"],
        dropna=False,
        as_index=False,
    ).agg(
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        MAE_mean=("MAE", "mean"),
        P95AE_mean=("P95AE", "mean"),
        MaxAE_mean=("MaxAE", "mean"),
        runtime_sec_mean=("runtime_sec", "mean"),
        n_runs=("RMSE", "count"),
    )
    summary.to_csv(results_dir / "synthetic_summary.csv", index=False)

    pd.DataFrame(noise_rows).to_csv(
        results_dir / "synthetic_noise_diagnostics.csv", index=False
    )
    eq = pd.DataFrame(equivalence_rows)
    eq.to_csv(results_dir / "synthetic_equivalence.csv", index=False)

    # Парное сравнение: одна и та же синтетическая реализация для KF и каждого h.
    keys = ["noise_type", "outlier_rate", "repetition"]
    baseline = raw.loc[raw["method"] == "KF", keys + ["RMSE"]].rename(
        columns={"RMSE": "KF_RMSE"}
    )
    robust = raw.loc[raw["method"] == "Correntropy-KF", keys + ["h", "RMSE"]].rename(
        columns={"RMSE": "Correntropy_RMSE"}
    )
    paired = robust.merge(baseline, on=keys, how="inner", validate="many_to_one")
    paired["delta_RMSE"] = paired["Correntropy_RMSE"] - paired["KF_RMSE"]
    paired_summary = paired.groupby(
        ["noise_type", "outlier_rate", "h"], as_index=False
    ).agg(
        mean_delta_RMSE_Correntropy_minus_KF=("delta_RMSE", "mean"),
        median_delta_RMSE=("delta_RMSE", "median"),
        correntropy_win_fraction=("delta_RMSE", lambda x: float(np.mean(x < 0))),
        n_pairs=("delta_RMSE", "count"),
    )
    paired_summary.to_csv(
        results_dir / "synthetic_paired_comparison.csv", index=False
    )

    print("\nЭксперимент завершён.")
    print(f"Результаты: {results_dir}")
    print("Файлы:")
    print("  synthetic_results.csv")
    print("  synthetic_summary.csv")
    print("  synthetic_noise_diagnostics.csv")
    print("  synthetic_equivalence.csv")
    print("  synthetic_paired_comparison.csv")
    if len(eq) and not bool(eq["passed"].all()):
        print("ПРЕДУПРЕЖДЕНИЕ: проверка эквивалентности при большом h не пройдена.")
    else:
        print("Проверка эквивалентности при большом h пройдена.")


if __name__ == "__main__":
    run()
