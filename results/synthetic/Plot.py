from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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


def plot_summary_vs_rate(
    summary_df: pd.DataFrame,
    out_dir: Path,
    target_sigma: list[float] | None = None,
):
    """Графики метрик (RMSE, MAE, P95AE) от доли выбросов для KF и выбранных σ."""
    metrics = [
        col
        for col in ["RMSE_mean", "MAE_mean", "P95AE_mean", "MaxAE_mean"]
        if col in summary_df.columns
    ]
    if (
        not metrics
        or "outlier_rate" not in summary_df.columns
        or "noise_type" not in summary_df.columns
    ):
        return

    all_sigma = sorted(
        summary_df.loc[summary_df["method"] == "Correntropy-KF", "h"]
        .dropna()
        .unique()
    )
    if target_sigma is None:
        if len(all_sigma) <= 3:
            chosen_sigma = all_sigma
        else:
            idx = np.linspace(0, len(all_sigma) - 1, 3, dtype=int)
            chosen_sigma = [all_sigma[i] for i in idx]
    else:
        chosen_sigma = [s for s in target_sigma if s in all_sigma]

    for metric in metrics:
        for noise_type, part in summary_df.groupby("noise_type"):
            fig, ax = plt.subplots(figsize=(7.5, 4.5))

            kf_part = part[part["method"] == "KF"].sort_values("outlier_rate")
            if not kf_part.empty:
                ax.plot(
                    kf_part["outlier_rate"] * 100.0,
                    kf_part[metric],
                    marker="s",
                    linewidth=2.0,
                    linestyle="--",
                    label="KF",
                )

            ckf_part = part[part["method"] == "Correntropy-KF"]
            for sigma_val in chosen_sigma:
                sub = ckf_part[np.isclose(ckf_part["h"], sigma_val)].sort_values(
                    "outlier_rate"
                )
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
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / f"rate_{metric}_{noise_type}.png", dpi=150)
            plt.close(fig)


def plot_sensitivity_to_sigma(summary_df: pd.DataFrame, out_dir: Path):
    """Зависимость RMSE_mean от ширины ядра σ при фиксированных долях выбросов."""
    if "h" not in summary_df.columns or "RMSE_mean" not in summary_df.columns:
        return

    ckf_df = summary_df[summary_df["method"] == "Correntropy-KF"].dropna(
        subset=["h"]
    )
    kf_df = summary_df[summary_df["method"] == "KF"]
    if ckf_df.empty:
        return

    for noise_type, part in ckf_df.groupby("noise_type"):
        kf_type = kf_df[kf_df["noise_type"] == noise_type]
        rates = sorted(part["outlier_rate"].unique())

        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        for rate in rates:
            sub = part[np.isclose(part["outlier_rate"], rate)].sort_values("h")
            ax.plot(
                sub["h"],
                sub["RMSE_mean"],
                marker="o",
                label=f"Correntropy-KF ({rate * 100.0:.0f}%)",
            )
            kf_rate = kf_type[np.isclose(kf_type["outlier_rate"], rate)]
            if not kf_rate.empty:
                kf_val = float(kf_rate["RMSE_mean"].iloc[0])
                ax.axhline(
                    kf_val,
                    linestyle=":",
                    alpha=0.5,
                    label=(
                        f"KF ({rate * 100.0:.0f}%)"
                        if rate in (0.05, 0.10, 0.20)
                        else None
                    ),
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


def plot_paired_comparison(paired_df: pd.DataFrame, out_dir: Path):
    """Парное сравнение: delta_RMSE = Correntropy_RMSE - KF_RMSE и доля побед."""
    if paired_df is None or paired_df.empty:
        return

    col_delta = "mean_delta_RMSE_Correntropy_minus_KF"
    if col_delta not in paired_df.columns:
        return

    all_sigma = sorted(paired_df["h"].dropna().unique())
    chosen_sigma = (
        all_sigma
        if len(all_sigma) <= 4
        else [all_sigma[i] for i in np.linspace(0, len(all_sigma) - 1, 4, dtype=int)]
    )

    for noise_type, part in paired_df.groupby("noise_type"):
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for sigma_val in chosen_sigma:
            sub = part[np.isclose(part["h"], sigma_val)].sort_values("outlier_rate")
            ax.plot(
                sub["outlier_rate"] * 100.0,
                sub[col_delta],
                marker="o",
                label=f"σ={sigma_val:g}",
            )

        ax.axhline(
            0.0,
            color="black",
            linestyle="--",
            linewidth=1.0,
            alpha=0.7,
            label="Паритет с KF (0)",
        )
        ax.set(
            title=f"Парная разница ΔRMSE (Correntropy - KF) ({noise_type})",
            xlabel="Доля выбросов, %",
            ylabel="Среднее ΔRMSE (< 0 — выигрыш Correntropy-KF)",
        )
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"paired_delta_RMSE_{noise_type}.png", dpi=150)
        plt.close(fig)

    if "correntropy_win_fraction" in paired_df.columns:
        for noise_type, part in paired_df.groupby("noise_type"):
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            for sigma_val in chosen_sigma:
                sub = part[np.isclose(part["h"], sigma_val)].sort_values(
                    "outlier_rate"
                )
                ax.plot(
                    sub["outlier_rate"] * 100.0,
                    sub["correntropy_win_fraction"] * 100.0,
                    marker="o",
                    label=f"σ={sigma_val:g}",
                )
            ax.axhline(
                50.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7
            )
            ax.set(
                title=f"Доля прогонов с улучшением RMSE ({noise_type})",
                xlabel="Доля выбросов, %",
                ylabel="Доля побед Correntropy-KF, %",
            )
            ax.set_ylim(-2, 102)
            ax.grid(True, alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(
                out_dir / f"paired_win_fraction_{noise_type}.png", dpi=150
            )
            plt.close(fig)


def plot_noise_diagnostics(noise_df: pd.DataFrame, out_dir: Path):
    """Диагностика амплитуды шума на чистых точках и на выбросах."""
    if noise_df is None or noise_df.empty:
        return
    req = {"noise_type", "outlier_rate", "clean_error_p95", "outlier_error_p95"}
    if not req.issubset(noise_df.columns):
        return

    agg = noise_df.groupby(
        ["noise_type", "outlier_rate"], as_index=False
    ).agg(
        clean_p95=("clean_error_p95", "mean"),
        outlier_p95=("outlier_error_p95", "mean"),
    )

    for noise_type, part in agg.groupby("noise_type"):
        part = part.sort_values("outlier_rate")
        fig, ax = plt.subplots(figsize=(7.2, 4.3))
        ax.plot(
            part["outlier_rate"] * 100.0,
            part["clean_p95"],
            marker="o",
            label="Обычный шум (P95 |ошибки| вне выбросов)",
        )
        ax.plot(
            part["outlier_rate"] * 100.0,
            part["outlier_p95"],
            marker="s",
            label="Загрязнённые точки (P95 |ошибки| на маске)",
        )
        ax.set(
            title=f"Масштаб шума и выбросов ({noise_type})",
            xlabel="Доля выбросов, %",
            ylabel="Абсолютная ошибка, P95",
        )
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"noise_p95_{noise_type}.png", dpi=150)
        plt.close(fig)


def generate_all_plots(
    data_dir: str | Path = ".",
    out_dir: str | Path = "plots_synthetic",
):
    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary_df = _load_csv_if_nonempty(data_path / "synthetic_summary.csv")
    paired_df = _load_csv_if_nonempty(
        data_path / "synthetic_paired_comparison.csv"
    )
    noise_df = _load_csv_if_nonempty(
        data_path / "synthetic_noise_diagnostics.csv"
    )
    _ = _load_csv_if_nonempty(data_path / "synthetic_results.csv")
    _ = _load_csv_if_nonempty(data_path / "synthetic_equivalence.csv")

    if summary_df is not None:
        plot_summary_vs_rate(summary_df, out_path)
        plot_sensitivity_to_sigma(summary_df, out_path)

    if paired_df is not None:
        plot_paired_comparison(paired_df, out_path)

    if noise_df is not None:
        plot_noise_diagnostics(noise_df, out_path)

    print(f"Готово. Графики сохранены в: {out_path.resolve()}")


if __name__ == "__main__":
    generate_all_plots()