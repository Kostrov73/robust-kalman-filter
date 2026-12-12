
import numpy as np
import time


def kalman_filter(
    measurements,
    coolant,
    p_proxy,
    model,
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

    if len(z) == 0:
        return np.array([]), np.array([]), 0.0

    start = time.perf_counter()

    estimates = np.empty(len(z))
    innovations = np.zeros(len(z))

    x = float(
        z[0] if initial_estimate is None
        else initial_estimate
    )

    P = float(initial_covariance)

    estimates[0] = x

    for k in range(1, len(z)):

        # 1. Прогноз состояния
        x_pred = model.predict(
            x,
            coolant[k - 1],
            p_proxy[k - 1]
        )

        # 2. Прогноз ковариации
        P_pred = (
            model.a ** 2 * P
            + model.q
        )

        # 3. Инновация
        innovation = z[k] - x_pred

        # 4. Дисперсия инновации
        S = P_pred + model.r

        # 5. Коэффициент Калмана
        K = (
            P_pred / S
            if S > 0 else 0.0
        )

        # 6. Коррекция
        x = x_pred + K * innovation

        P = max(
            (1.0 - K) * P_pred,
            0.0
        )

        estimates[k] = x
        innovations[k] = innovation

    runtime = time.perf_counter() - start

    return estimates, innovations, runtime
