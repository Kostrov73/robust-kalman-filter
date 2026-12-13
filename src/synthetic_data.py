"""Генерация контролируемых синтетических температурных данных."""

from dataclasses import dataclass
import numpy as np


@dataclass
class SyntheticSample:
    temperature_true: np.ndarray
    coolant: np.ndarray
    p_proxy: np.ndarray
    measurements: np.ndarray
    outlier_mask: np.ndarray
    measurement_error: np.ndarray
    measurement_sigma: float


def _validate_rate(rate):
    rate = float(rate)
    if not 0.0 <= rate <= 1.0:
        raise ValueError("outlier_rate должен находиться в диапазоне [0, 1].")
    return rate


def generate_inputs(n_steps, rng):
    """Плавные, но изменяющиеся входы охлаждения и нагрузки."""
    t = np.arange(n_steps, dtype=float)
    phase1, phase2 = rng.uniform(0, 2*np.pi, size=2)

    coolant = (
        30.0
        + 3.0 * np.sin(2*np.pi*t/900.0 + phase1)
        + 0.8 * np.sin(2*np.pi*t/230.0 + phase2)
        + rng.normal(0.0, 0.12, n_steps)
    )
    coolant = np.clip(coolant, 20.0, 40.0)

    load = (
        0.55
        + 0.22 * np.sin(2*np.pi*t/650.0 + phase2)
        + 0.12 * np.sin(2*np.pi*t/170.0 + phase1)
        + rng.normal(0.0, 0.025, n_steps)
    )
    load = np.clip(load, 0.05, 1.0)
    # Аналог используемого в реальном проекте proxy нагрузки.
    p_proxy = load
    return coolant, p_proxy


def generate_temperature(
    coolant,
    p_proxy,
    rng,
    a=0.995,
    b=0.005,
    c=0.20,
    d=0.10,
    process_sigma=0.02,
    initial_temperature=55.0,
):
    """
    Истинный процесс:
      T[k+1] = a*T[k] + b*coolant[k] + c*p_proxy[k] + d + w[k].
    """
    coolant = np.asarray(coolant, dtype=float)
    p_proxy = np.asarray(p_proxy, dtype=float)
    if coolant.ndim != 1 or p_proxy.ndim != 1 or len(coolant) != len(p_proxy):
        raise ValueError("coolant и p_proxy должны быть одномерными массивами одинаковой длины.")
    if len(coolant) < 2:
        raise ValueError("Для эксперимента требуется не менее двух временных точек.")
    if not 0.0 < float(a) < 1.0:
        raise ValueError("Для этой модели коэффициент a должен находиться между 0 и 1.")
    if process_sigma < 0:
        raise ValueError("process_sigma не может быть отрицательным.")

    truth = np.empty(len(coolant), dtype=float)
    truth[0] = float(initial_temperature)
    process_noise = rng.normal(0.0, process_sigma, len(coolant) - 1)

    for k in range(1, len(coolant)):
        truth[k] = (
            a * truth[k-1]
            + b * coolant[k-1]
            + c * p_proxy[k-1]
            + d
            + process_noise[k-1]
        )
    return truth


def contaminate(
    truth,
    measurement_sigma,
    outlier_rate,
    outlier_type,
    rng,
    impulse_sigma=12.0,
    gaussian_scale=10.0,
    student_t_df=3.0,
):
    """Добавляет обычный Gaussian-шум и заданный тип загрязнения."""
    truth = np.asarray(truth, dtype=float)
    if truth.ndim != 1 or len(truth) < 2:
        raise ValueError("truth должен быть одномерным массивом длиной не менее 2.")

    sigma = float(measurement_sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("measurement_sigma должен быть положительным.")
    rate = _validate_rate(outlier_rate)

    measured = truth + rng.normal(0.0, sigma, len(truth))
    mask = np.zeros(len(truth), dtype=bool)
    count = int(round(len(truth) * rate))

    if count == 0:
        return measured, mask

    indices = rng.choice(len(truth), size=count, replace=False)
    mask[indices] = True

    if outlier_type == "impulsive":
        amplitude = max(float(impulse_sigma) * sigma, 5.0 * sigma)
        signs = rng.choice(np.array([-1.0, 1.0]), size=count)
        measured[indices] += signs * amplitude

    elif outlier_type == "gaussian_contamination":
        large_sigma = sigma * float(gaussian_scale)
        if large_sigma <= 0:
            raise ValueError("gaussian_scale должен быть положительным.")
        measured[indices] = truth[indices] + rng.normal(0.0, large_sigma, count)

    elif outlier_type == "student_t":
        df = float(student_t_df)
        if df <= 2.0:
            raise ValueError("student_t_df должен быть больше 2 для конечной дисперсии.")
        # Нормировка обеспечивает Var(noise) = measurement_sigma**2.
        scale = sigma * np.sqrt((df - 2.0) / df)
        measured[indices] = truth[indices] + rng.standard_t(df, count) * scale

    else:
        raise ValueError(f"Неизвестный тип шума: {outlier_type}")

    return measured, mask


def generate_sample(
    n_steps,
    seed,
    measurement_sigma=0.50,
    process_sigma=0.02,
    outlier_rate=0.05,
    outlier_type="impulsive",
    model_parameters=None,
    impulse_sigma=12.0,
    gaussian_scale=10.0,
    student_t_df=3.0,
):
    rng = np.random.default_rng(int(seed))
    coolant, p_proxy = generate_inputs(int(n_steps), rng)
    params = dict(model_parameters or {})
    truth = generate_temperature(
        coolant, p_proxy, rng,
        process_sigma=process_sigma,
        **params,
    )
    # Отдельный генератор шума делает этапы воспроизводимыми и независимыми.
    noise_rng = np.random.default_rng(int(seed) + 917_431)
    measurements, mask = contaminate(
        truth,
        measurement_sigma,
        outlier_rate,
        outlier_type,
        noise_rng,
        impulse_sigma=impulse_sigma,
        gaussian_scale=gaussian_scale,
        student_t_df=student_t_df,
    )
    return SyntheticSample(
        temperature_true=truth,
        coolant=coolant,
        p_proxy=p_proxy,
        measurements=measurements,
        outlier_mask=mask,
        measurement_error=measurements-truth,
        measurement_sigma=float(measurement_sigma),
    )
