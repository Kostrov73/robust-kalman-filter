
import numpy as np


def robust_scale(values):
    values = np.asarray(values, dtype=float)

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return 1.0

    med = np.median(values)

    mad = np.median(
        np.abs(values - med)
    )

    scale = 1.4826 * mad

    if not np.isfinite(scale) or scale < 1e-9:
        scale = np.std(values)

    if not np.isfinite(scale) or scale < 1e-9:
        scale = max(
            abs(float(np.median(values))) * 0.01,
            1.0
        )

    return float(scale)


def contaminate_measurements(
    reference,
    measurement_sigma,
    outlier_rate,
    outlier_type,
    rng,
    config
):
    reference = np.asarray(
        reference,
        dtype=float
    )

    sigma = max(
        float(measurement_sigma),
        1e-9
    )

    # Обычный шум добавляется ко всем точкам
    measured = (
        reference
        + rng.normal(0.0, sigma, size=len(reference))
    )

    n = len(reference)

    count = int(round(n * outlier_rate))

    mask = np.zeros(n, dtype=bool)

    if count <= 0:
        return measured, mask

    indices = rng.choice(
        n,
        size=min(count, n),
        replace=False
    )

    mask[indices] = True

    if outlier_type == "impulsive":

        diff_scale = (
            robust_scale(np.diff(reference))
            / np.sqrt(2.0)
            if n > 1
            else robust_scale(reference)
        )

        amplitude = max(
            diff_scale * config["impulse_scale"],
            sigma * 5.0
        )

        signs = rng.choice(
            [-1.0, 1.0],
            size=len(indices)
        )

        measured[indices] += (
            signs * amplitude
        )

    elif outlier_type == "gaussian_contamination":

        large_sigma = (
            sigma
            * config["gaussian_contamination_scale"]
        )

        measured[indices] = (
            reference[indices]
            + rng.normal(
                0.0,
                large_sigma,
                size=len(indices)
            )
        )

    elif outlier_type == "student_t":

        df = float(config["student_t_df"])

        if df <= 0:
            raise ValueError(
                "student_t_df должен быть положительным."
            )

        if df > 2:
            scale = sigma * np.sqrt(
                (df - 2.0) / df
            )
        else:
            scale = sigma

        measured[indices] = (
            reference[indices]
            + rng.standard_t(
                df,
                size=len(indices)
            ) * scale
        )

    else:
        raise ValueError(
            f"Неизвестный тип выбросов: {outlier_type}"
        )

    return measured, mask
