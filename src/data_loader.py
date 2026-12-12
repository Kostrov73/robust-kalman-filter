
from pathlib import Path
import pandas as pd
import numpy as np


def load_dataset(config):
    path = Path(config["data"]["csv_path"])

    if not path.exists():
        raise FileNotFoundError(
            f"CSV не найден: {path.resolve()}. "
            "Проверьте путь в config.json."
        )

    raw = pd.read_csv(path)
    cols = config["columns"]

    required = [
        "profile_id",
        "temperature",
        "coolant",
        "i_d",
        "i_q"
    ]

    missing = [
        cols[k] for k in required
        if cols[k] not in raw.columns
    ]

    if missing:
        raise ValueError(
            f"Не найдены столбцы: {missing}. "
            f"Доступные столбцы: {list(raw.columns)}"
        )

    rename = {
        cols[k]: k for k in required
    }

    time_col = cols.get("time")

    if time_col:
        if time_col not in raw.columns:
            raise ValueError(
                f"Столбец времени {time_col} отсутствует."
            )
        rename[time_col] = "time"

    df = raw.rename(columns=rename).copy()

    numeric = [
        "temperature",
        "coolant",
        "i_d",
        "i_q"
    ]

    for col in numeric:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    before = len(df)

    df = df.dropna(
        subset=["profile_id"] + numeric
    )

    print(
        f"Удалено строк с пропусками: "
        f"{before - len(df)}"
    )

    if "time" in df.columns:
        numeric_time = pd.to_numeric(
            df["time"], errors="coerce"
        )

        if numeric_time.notna().all():
            df["_sort_time"] = numeric_time
        else:
            parsed = pd.to_datetime(
                df["time"], errors="coerce"
            )

            if parsed.notna().all():
                df["_sort_time"] = parsed
            else:
                df["_sort_time"] = (
                    df["time"].astype(str)
                )

        df = df.sort_values(
            ["profile_id", "_sort_time"],
            kind="stable"
        )

        df = df.drop(columns="_sort_time")

    df["profile_id"] = (
        df["profile_id"].astype(str)
    )

    # Прокси электрической нагрузки.
    df["p_proxy"] = (
        df["i_d"] ** 2 + df["i_q"] ** 2
    )

    df = df.replace(
        [np.inf, -np.inf], np.nan
    )

    df = df.dropna(
        subset=["temperature", "coolant", "p_proxy"]
    )

    print(f"Загружено наблюдений: {len(df)}")
    print(
        f"Количество профилей: "
        f"{df['profile_id'].nunique()}"
    )

    return df.reset_index(drop=True)
