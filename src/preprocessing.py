
import numpy as np


def split_profile_ids(
    profile_ids,
    train_ratio=0.70,
    val_ratio=0.15,
    test_ratio=0.15,
    seed=42
):
    ratios = np.array([
        train_ratio,
        val_ratio,
        test_ratio
    ])

    if (
        np.any(ratios < 0)
        or not np.isclose(ratios.sum(), 1.0)
    ):
        raise ValueError(
            "Доли должны быть неотрицательными "
            "и в сумме равняться 1."
        )

    ids = np.array(
        sorted(set(profile_ids)),
        dtype=object
    )

    if len(ids) < 3:
        raise ValueError(
            "Для разделения необходимо "
            "минимум 3 профиля."
        )

    rng = np.random.default_rng(seed)
    rng.shuffle(ids)

    n = len(ids)

    n_train = max(
        1, int(round(n * train_ratio))
    )

    n_val = max(
        1, int(round(n * val_ratio))
    )

    if n_train + n_val >= n:
        n_train = n - 2
        n_val = 1

    train = ids[:n_train]

    val = ids[
        n_train:n_train + n_val
    ]

    test = ids[
        n_train + n_val:
    ]

    return (
        set(train),
        set(val),
        set(test)
    )


def profile_to_arrays(df):
    result = {}

    for profile_id, group in df.groupby(
        "profile_id",
        sort=False
    ):
        group = group.reset_index(drop=True)

        if len(group) < 3:
            continue

        result[str(profile_id)] = {
            "temperature":
                group["temperature"].to_numpy(float),

            "coolant":
                group["coolant"].to_numpy(float),

            "p_proxy":
                group["p_proxy"].to_numpy(float)
        }

    if not result:
        raise ValueError(
            "Нет профилей достаточной длины."
        )

    return result
