from pathlib import Path
import re
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET_SIGMA = 3.0
CKF_COLOR = "#1f77b4"
KF_COLOR = "#ff7f0e"


def _clean_conflict_rows(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if df.empty:
        return df
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    if len(obj_cols) == 0:
        return df
    conflict_pattern = r"^(<<<<<<<|=======|>>>>>>>)"
    mask = pd.Series(False, index=df.index)
    for col in obj_cols:
        mask = mask | df[col].astype(str).str.match(conflict_pattern, na=False)
    if mask.any():
        print(
            f"Внимание: в {name} найдено {int(mask.sum())} строк с маркерами конфликта git — они пропущены."
        )
        df = df[~mask].copy()
    return df


def _sanitize_filename_part(value: object) -> str:
    s = str(value).strip()
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", s)
    s = s.strip(" .")
    return s or "unknown"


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
    df = _clean_conflict_rows(df, path.name)
    if df.empty:
        print(f"Пропущен (после очистки 0 строк): {path.name}")
        return None
    return df


def _get_sigma_col(df: pd.DataFrame) -> str | None:
    for col in ("sigma", "h"):
        if col in df.columns:
            return col
    return None


def _get_type_col(df: pd.DataFrame) -> str | None:
    for col in ("noise_type", "outlier_type"):
        if col in df.columns:
            return col
    return None


def _get_metric_cols(df: pd.DataFrame) -> list[str]:
    metrics = []
    for base in ("RMSE_mean", "MAE_mean", "RMSE", "MAE"):
        if base in df.columns:
            metrics.append(base)
    return metrics


def plot_summary_vs_rate(
    summary_df: pd.DataFrame,
    out_dir: Path,
    sigma_val: float = TARGET_SIGMA,
):
    """Графики метрик (RMSE_mean, MAE_mean) от доли выбросов для KF и Correntropy-KF (σ=3)."""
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

    for metric in metrics:
        for noise_type, part in summary_df.groupby(type_col):
            fig, ax = plt.subplots(figsize=(7.8, 4.6))

            ckf_sub = part[
                (part["method"] == "Correntropy-KF")
                & np.isclose(part[sigma_col], sigma_val, rtol=1e-5, atol=1e-8)
            ].sort_values("outlier_rate")
            if not ckf_sub.empty:
                ax.plot(
                    ckf_sub["outlier_rate"] * 100.0,
                    ckf_sub[metric],
                    color=CKF_COLOR,
                    marker="o",
                    linewidth=2.0,
                    label=f"Correntropy-KF (σ={sigma_val:g})",
                )

            kf_part = part[part["method"] == "KF"].sort_values("outlier_rate")
            if not kf_part.empty:
                ax.plot(
                    kf_part["outlier_rate"] * 100.0,
                    kf_part[metric],
                    color=KF_COLOR,
                    marker="o",
                    linewidth=2.0,
                    label="KF",
                )

            ax.set(
                title=f"{metric} vs доля выбросов ({noise_type}, σ={sigma_val:g})",
                xlabel="Доля выбросов, %",
                ylabel=metric,
            )
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8.5)
            fig.tight_layout()
            safe_type = _sanitize_filename_part(noise_type)
            fig.savefig(out_dir / f"rate_{metric}_{safe_type}.png", dpi=150)
            plt.close(fig)


def plot_sensitivity_to_sigma(
    summary_df: pd.DataFrame,
    out_dir: Path,
    sigma_val: float = TARGET_SIGMA,
):
    """Сравнение RMSE для Correntropy-KF (σ=3) и KF по долям выбросов."""
    sigma_col = _get_sigma_col(summary_df)
    type_col = _get_type_col(summary_df)
    rmse_col = (
        "RMSE_mean"
        if "RMSE_mean" in summary_df.columns
        else ("RMSE" if "RMSE" in summary_df.columns else None)
    )
    if sigma_col is None or type_col is None or rmse_col is None:
        return

    for noise_type, part in summary_df.groupby(type_col):
        ckf_sub = part[
            (part["method"] == "Correntropy-KF")
            & np.isclose(part[sigma_col], sigma_val, rtol=1e-5, atol=1e-8)
        ].sort_values("outlier_rate")
        kf_sub = part[part["method"] == "KF"].sort_values("outlier_rate")

        fig, ax = plt.subplots(figsize=(7.8, 4.6))
        if not ckf_sub.empty:
            ax.plot(
                ckf_sub["outlier_rate"] * 100.0,
                ckf_sub[rmse_col],
                color=CKF_COLOR,
                marker="o",
                linewidth=2.0,
                label=f"Correntropy-KF (σ={sigma_val:g})",
            )
        if not kf_sub.empty:
            ax.plot(
                kf_sub["outlier_rate"] * 100.0,
                kf_sub[rmse_col],
                color=KF_COLOR,
                marker="o",
                linewidth=2.0,
                label="KF",
            )

        ax.set(
            title=f"Сравнение {rmse_col}: Correntropy-KF (σ={sigma_val:g}) vs KF ({noise_type})",
            xlabel="Доля выбросов, %",
            ylabel=rmse_col,
        )
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        safe_type = _sanitize_filename_part(noise_type)
        fig.savefig(
            out_dir / f"sensitivity_sigma_{rmse_col}_{safe_type}.png", dpi=150
        )
        plt.close(fig)


def generate_all_plots(
    data_dir: str | Path | None = None,
    out_dir: str | Path = "plots_synthetic_sigma3",
):
    base_dir = Path(__file__).resolve().parent if data_dir is None else Path(data_dir)
    out_path = Path(out_dir)
    if not out_path.is_absolute():
        out_path = base_dir / out_path
    out_path.mkdir(parents=True, exist_ok=True)

    summary_df = _load_csv_if_nonempty(base_dir / "synthetic_summary.csv")

    if summary_df is not None:
        plot_summary_vs_rate(summary_df, out_path, sigma_val=TARGET_SIGMA)
        plot_sensitivity_to_sigma(summary_df, out_path, sigma_val=TARGET_SIGMA)

    print(f"Готово. Графики сохранены в: {out_path.resolve()}")


if __name__ == "__main__":
    generate_all_plots()