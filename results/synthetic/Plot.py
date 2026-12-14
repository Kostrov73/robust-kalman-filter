from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET_SIGMAS = [1.0, 2.0, 3.0, 5.0, 7.0, 20.0]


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


def _select_sigmas(available: np.ndarray, target: list[float]) -> list[float]:
    avail_sorted = sorted(float(x) for x in available)
    chosen = [
        s for s in target if any(np.isclose(s, a, rtol=1e-5, atol=1e-8) for a in avail_sorted)
    ]
    return chosen if chosen else avail_sorted


def plot_summary_vs_rate(
    summary_df: pd.DataFrame,
    out_dir: Path,
    target_sigma: list[float] | None = None,
):
    """Графики метрик (RMSE_mean, MAE_mean) от доли выбросов для KF и выбранных σ."""
    sigma_col = _get_sigma_col(summary_df)
    metrics = [
        col for col in ["RMSE_mean", "MAE_mean"] if col in summary_df.columns
    ]
    if (
        sigma_col is None
        or not metrics
        or "outlier_rate" not in summary_df.columns
        or "noise_type" not in summary_df.columns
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
        for noise_type, part in summary_df.groupby("noise_type"):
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
            for sigma_val in chosen_sigma:
                sub = ckf_part[
                    np.isclose(ckf_part[sigma_col], sigma_val, rtol=1e-5, atol=1e-8)
                ].sort_values("outlier_rate")
                if not sub.empty:
                    ax.plot(
                        sub["outlier_rate"] * 100.0,
                        sub[metric],
                        marker="o",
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


def plot_sensitivity_to_sigma(summary_df: pd.DataFrame, out_dir: Path):
    """Зависимость RMSE_mean от ширины ядра σ при фиксированных долях выбросов."""
    sigma_col = _get_sigma_col(summary_df)
    if sigma_col is None or "RMSE_mean" not in summary_df.columns:
        return

    ckf_df = summary_df[summary_df["method"] == "Correntropy-KF"].dropna(
        subset=[sigma_col]
    )
    kf_df = summary_df[summary_df["method"] == "KF"]
    if ckf_df.empty:
        return

    for noise_type, part in ckf_df.groupby("noise_type"):
        kf_type = kf_df[kf_df["noise_type"] == noise_type]
        rates = sorted(part["outlier_rate"].unique())

        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        for rate in rates:
            sub = part[np.isclose(part["outlier_rate"], rate)].sort_values(sigma_col)
            (line,) = ax.plot(
                sub[sigma_col],
                sub["RMSE_mean"],
                marker="o",
                linewidth=1.8,
                label=f"Correntropy-KF ({rate * 100.0:.0f}%)",
            )
            color = line.get_color()

            kf_rate = kf_type[np.isclose(kf_type["outlier_rate"], rate)]
            if not kf_rate.empty:
                kf_val = float(kf_rate["RMSE_mean"].iloc[0])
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
            title=f"Влияние параметра σ на RMSE_mean ({noise_type})",
            xlabel="Ширина ядра σ (логарифмическая шкала)",
            ylabel="RMSE_mean",
        )
        ax.grid(True, alpha=0.25)
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(
            out_dir / f"sensitivity_sigma_RMSE_{noise_type}.png", dpi=150
        )
        plt.close(fig)


def generate_all_plots(
    data_dir: str | Path = ".",
    out_dir: str | Path = "plots_synthetic",
):
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary_df = _load_csv_if_nonempty(data_path / "synthetic_summary.csv")

    if summary_df is not None:
        plot_summary_vs_rate(summary_df, out_path, target_sigma=TARGET_SIGMAS)
        plot_sensitivity_to_sigma(summary_df, out_path)

    print(f"Готово. Графики сохранены в: {out_path.resolve()}")


if __name__ == "__main__":
    generate_all_plots()