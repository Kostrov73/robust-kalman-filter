from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET_SIGMAS = [1.0, 2.0, 3.0, 5.0, 7.0, 20.0]

SIGMA_COLORS: dict[float, str] = {
    1.0: "#1f77b4",
    2.0: "#ff7f0e",
    3.0: "#2ca02c",
    5.0: "#d62728",
    7.0: "#9467bd",
    20.0: "#8c564b",
}

FALLBACK_COLORS = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def _load_csv_if_nonempty(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size == 0:
        print(f"Пропущен (файл отсутствует или пуст): {path.name}")
        return None
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        print(f"Пропущен (нет данных в CSV): {path.name}")
        return None
    if df.empty:
        print(f"Пропущен (0 строк): {path.name}")
        return None
    return df


def _get_sigma_col(df: pd.DataFrame) -> str | None:
    for col in ("sigma", "h"):
        if col in df.columns:
            return col
    return None


def _get_type_col(df: pd.DataFrame) -> str | None:
    for col in ("outlier_type", "noise_type"):
        if col in df.columns:
            return col
    return None


def _get_metric_cols(df: pd.DataFrame) -> list[str]:
    metrics = []
    for base in ("RMSE", "MAE"):
        for cand in (base, f"{base}_mean"):
            if cand in df.columns:
                metrics.append(cand)
                break
    return metrics


def _select_sigmas(available: np.ndarray, target: list[float]) -> list[float]:
    avail_sorted = sorted(float(x) for x in available if np.isfinite(x))
    chosen = [
        s
        for s in target
        if any(np.isclose(s, a, rtol=1e-5, atol=1e-8) for a in avail_sorted)
    ]
    return chosen if chosen else avail_sorted


def _color_for_sigma(sigma_val: float, idx: int) -> str:
    for target_s, col in SIGMA_COLORS.items():
        if np.isclose(sigma_val, target_s, rtol=1e-5, atol=1e-8):
            return col
    return FALLBACK_COLORS[idx % len(FALLBACK_COLORS)]


def plot_summary_vs_rate(
    summary_df: pd.DataFrame,
    out_dir: Path,
    target_sigma: list[float] | None = None,
):
    """Графики метрик (RMSE, MAE) от доли выбросов для KF и выбранных σ."""
    sigma_col = _get_sigma_col(summary_df)
    type_col = _get_type_col(summary_df)
    metrics = _get_metric_cols(summary_df)
    if (
        sigma_col is None
        or type_col is None
        or not metrics
        or "outlier_rate" not in summary_df.columns
    ):
        return

    all_sigma = (
        summary_df.loc[summary_df["method"] == "Correntropy-KF", sigma_col]
        .dropna()
        .unique()
    )
    chosen_sigma = _select_sigmas(
        all_sigma, TARGET_SIGMAS if target_sigma is None else target_sigma
    )

    for metric in metrics:
        for noise_type, part in summary_df.groupby(type_col):
            fig, ax = plt.subplots(figsize=(7.8, 4.6))

            kf_part = part[part["method"] == "KF"].sort_values("outlier_rate")
            if not kf_part.empty:
                ax.plot(
                    kf_part["outlier_rate"] * 100.0,
                    kf_part[metric],
                    color="black",
                    marker="s",
                    linewidth=2.2,
                    linestyle="--",
                    label="KF",
                )

            ckf_part = part[part["method"] == "Correntropy-KF"]
            for idx, sigma_val in enumerate(chosen_sigma):
                sub = ckf_part[
                    np.isclose(ckf_part[sigma_col], sigma_val, rtol=1e-5, atol=1e-8)
                ].sort_values("outlier_rate")
                if not sub.empty:
                    ax.plot(
                        sub["outlier_rate"] * 100.0,
                        sub[metric],
                        color=_color_for_sigma(sigma_val, idx),
                        marker="o",
                        linewidth=1.8,
                        label=f"Correntropy-KF (σ={sigma_val:g})",
                    )

            ax.set(
                title=f"{metric} vs доля выбросов ({noise_type})",
                xlabel="Доля выбросов, %",
                ylabel=metric,
            )
            ax.grid(True, alpha=0.25)
            ax.legend(ncol=2, fontsize=8.5)
            fig.tight_layout()
            fig.savefig(out_dir / f"rate_{metric}_{noise_type}.png", dpi=150)
            plt.close(fig)


def plot_sensitivity_to_sigma(
    summary_df: pd.DataFrame,
    out_dir: Path,
    target_sigma: list[float] | None = None,
):
    """Зависимость RMSE от ширины ядра σ при фиксированных долях выбросов."""
    sigma_col = _get_sigma_col(summary_df)
    type_col = _get_type_col(summary_df)
    rmse_col = (
        "RMSE"
        if "RMSE" in summary_df.columns
        else ("RMSE_mean" if "RMSE_mean" in summary_df.columns else None)
    )
    if sigma_col is None or type_col is None or rmse_col is None:
        return

    ckf_df = summary_df[summary_df["method"] == "Correntropy-KF"].dropna(
        subset=[sigma_col]
    )
    kf_df = summary_df[summary_df["method"] == "KF"]
    if ckf_df.empty:
        return

    target_list = TARGET_SIGMAS if target_sigma is None else target_sigma
    chosen_sigma = _select_sigmas(ckf_df[sigma_col].dropna().unique(), target_list)

    for noise_type, part in ckf_df.groupby(type_col):
        part_filtered = part[
            part[sigma_col].apply(
                lambda x: any(
                    np.isclose(x, s, rtol=1e-5, atol=1e-8) for s in chosen_sigma
                )
            )
        ]
        kf_type = kf_df[kf_df[type_col] == noise_type]
        rates = sorted(part_filtered["outlier_rate"].unique())

        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        for rate in rates:
            sub = part_filtered[
                np.isclose(part_filtered["outlier_rate"], rate)
            ].sort_values(sigma_col)
            (line,) = ax.plot(
                sub[sigma_col],
                sub[rmse_col],
                marker="o",
                linewidth=1.8,
                label=f"Correntropy-KF ({rate * 100.0:.0f}%)",
            )
            color = line.get_color()

            kf_rate = kf_type[np.isclose(kf_type["outlier_rate"], rate)]
            if not kf_rate.empty:
                kf_val = float(kf_rate[rmse_col].iloc[0])
                ax.axhline(
                    kf_val,
                    color=color,
                    linestyle="--",
                    linewidth=1.4,
                    alpha=0.85,
                    label=f"KF ({rate * 100.0:.0f}%)",
                )

        ax.set_xscale("log")
        ax.set(
            title=f"Влияние параметра σ на {rmse_col} ({noise_type})",
            xlabel="Ширина ядра σ (логарифмическая шкала)",
            ylabel=rmse_col,
        )
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(
            out_dir / f"sensitivity_sigma_{rmse_col}_{noise_type}.png", dpi=150
        )
        plt.close(fig)


def generate_all_plots(
    data_dir: str | Path = ".",
    out_dir: str | Path = "plots_sensitivity",
):
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary_df = _load_csv_if_nonempty(data_path / "sensitivity_h_summary.csv")
    if summary_df is None:
        summary_df = _load_csv_if_nonempty(data_path / "synthetic_summary.csv")

    if summary_df is not None:
        plot_summary_vs_rate(summary_df, out_path, target_sigma=TARGET_SIGMAS)
        plot_sensitivity_to_sigma(summary_df, out_path, target_sigma=TARGET_SIGMAS)

    print(f"Готово. Графики сохранены в: {out_path.resolve()}")


if __name__ == "__main__":
    generate_all_plots()