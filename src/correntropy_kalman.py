
import time
import numpy as np


def correntropy_kalman(
    measurements,
    coolant,
    p_proxy,
    model,
    h=1.0,
    initial_covariance=10.0,
    initial_estimate=None
):
    """
    Correntropy-weighted Kalman Filter.

    Вес измерения определяется гауссовским ядром:
        weight = exp(-u^2 / (2 * h^2))

    где:
        u = innovation / sqrt(S)
        S = P_pred + R

    Эффективная дисперсия измерения:
        R_eff = R / weight

    Возвращает:
        estimates, innovations, weights, runtime
    """

    z = np.asarray(measurements, dtype=float)
    coolant = np.asarray(coolant, dtype=float)
    p_proxy = np.asarray(p_proxy, dtype=float)

    # Проверка размерностей
    if not (
        z.ndim == 1
        and coolant.ndim == 1
        and p_proxy.ndim == 1
    ):
        raise ValueError(
            "Все входные массивы должны быть одномерными."
        )

    if not (
        len(z) == len(coolant) == len(p_proxy)
    ):
        raise ValueError(
            "Размеры входных массивов не совпадают."
        )

    if not (
        np.all(np.isfinite(z))
        and np.all(np.isfinite(coolant))
        and np.all(np.isfinite(p_proxy))
    ):
        raise ValueError(
            "Входные массивы содержат NaN или Inf."
        )

    h = float(h)

    if not np.isfinite(h) or h <= 0:
        raise ValueError(
            "Параметр h должен быть положительным и конечным."
        )

    R = float(model.r)
    Q = float(model.q)
    a = float(model.a)

    if not np.isfinite(R) or R <= 0:
        raise ValueError(
            "Дисперсия измерительного шума R должна быть положительной."
        )

    if not np.isfinite(Q) or Q < 0:
        raise ValueError(
            "Дисперсия процессного шума Q должна быть неотрицательной."
        )

    initial_covariance = float(initial_covariance)

    if (
        not np.isfinite(initial_covariance)
        or initial_covariance < 0
    ):
        raise ValueError(
            "Начальная ковариация должна быть конечной "
            "и неотрицательной."
        )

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

    if not np.isfinite(x):
        raise ValueError(
            "Начальная оценка должна быть конечной."
        )

    P = initial_covariance

    # Первая оценка инициализируется первым измерением.
    estimates[0] = x

    # Нижняя граница веса нужна для численной устойчивости.
    weight_floor = 1e-12

    for k in range(1, len(z)):

        # 1. Прогноз состояния
        x_pred = model.predict(
            x,
            coolant[k - 1],
            p_proxy[k - 1]
        )

        # 2. Прогноз ковариации
        P_pred = a ** 2 * P + Q
        P_pred = max(float(P_pred), 0.0)

        # 3. Инновация
        innovation = z[k] - x_pred

        # Инновационная дисперсия
        S = max(P_pred + R, 1e-15)

        # 4. Нормированная инновация
        normalized = (
            abs(innovation) / np.sqrt(S)
        )

        # 5. Correntropy weight
        scaled_innovation = normalized / h

        # Вычисление веса с защитой от переполнения
        threshold = np.sqrt(
            -2.0 * np.log(weight_floor)
        )

        if scaled_innovation >= threshold:
            weight = weight_floor
        else:
            weight = np.exp(
                -0.5 * scaled_innovation ** 2
            )

        weight = max(
            float(weight),
            weight_floor
        )

        # 6. Эффективная дисперсия измерения
        R_eff = R / weight

        # 7. Робастный коэффициент Калмана
        S_eff = P_pred + R_eff

        K = (
            P_pred / S_eff
            if S_eff > 0
            else 0.0
        )

        # 8. Коррекция оценки
        x = x_pred + K * innovation

        # 9. Коррекция ковариации
        P = max(
            (1.0 - K) * P_pred,
            0.0
        )

        # Сохранение результатов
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
