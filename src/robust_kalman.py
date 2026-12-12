
import numpy as np
import time


def huber_robust_kalman(
    measurements,
    coolant,
    p_proxy,
    model,
    delta=2.5,
    initial_covariance=10.0,
    initial_estimate=None
):
    z = np.asarray(measurements, dtype=float)
    coolant = np.asarray(coolant, dtype=float)
    p_proxy = np.asarray(p_proxy, dtype=float)

    if not (
        len(z) == len(coolant) == len(p_proxy)
    ):
        raise ValueError("Размеры входных массивов не совпадают.")

    if delta <= 0:
        raise ValueError("delta должен быть положительным.")

    if len(z) == 0:
        return (
            np.array([]),
            np.array([]),
            np.array([]),
            0.0
        )

    start = time.perf_counter()

    estimates = np.empty(len(z))
    innovations = np.zeros(len(z))
    weights = np.ones(len(z))

    x = float(
        z[0] if initial_estimate is None
        else initial_estimate
    )

    P = float(initial_covariance)

    estimates[0] = x

    for k in range(1, len(z)):

        # Прогноз
        x_pred = model.predict(
            x,
            coolant[k - 1],
            p_proxy[k - 1]
        )

        P_pred = (
            model.a ** 2 * P
            + model.q
        )

        # Инновация
        innovation = z[k] - x_pred

        S = P_pred + model.r

        normalized = (
            abs(innovation)
            / np.sqrt(max(S, 1e-15))
        )

        # Huber weight
        if normalized <= delta:
            weight = 1.0
        else:
            weight = (
                delta / max(normalized, 1e-15)
            )

        # Эффективная дисперсия измерения
        r_eff = model.r / (weight ** 2)

        S_eff = P_pred + r_eff

        K = (
            P_pred / S_eff
            if S_eff > 0 else 0.0
        )

        # Робастная коррекция
        x = x_pred + K * innovation

        P = max(
            (1.0 - K) * P_pred,
            0.0
        )

        estimates[k] = x
        innovations[k] = innovation
        weights[k] = weight

    runtime = time.perf_counter() - start

    return (
        estimates,
        innovations,
        weights,
        runtime
    )
