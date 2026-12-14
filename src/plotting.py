
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_example(
    path,
    reference,
    measurements,
    kf,
    correntropy_estimate,
    weights,
    title
):
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    n = min(
        len(reference),
        1500
    )

    x = np.arange(n)

    # ---------------------------------
    # Температурные оценки
    # ---------------------------------

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    ax.plot(
        x,
        reference[:n],
        label="Опорная температура"
    )

    ax.plot(
        x,
        measurements[:n],
        label="Измерения",
        alpha=0.45
    )

    ax.plot(
        x,
        kf[:n],
        label="KF"
    )

    ax.plot(
        x,
        correntropy_estimate[:n],
        label="Correntropy-KF"
    )

    ax.set(
        title=title,
        xlabel="Индекс отсчёта",
        ylabel="Температура"
    )

    ax.grid(
        True,
        alpha=0.25
    )

    ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

    # ---------------------------------
    # Диагностика correntropy-весов
    # ---------------------------------

    weight_path = path.with_name(
        path.stem + "_weights.png"
    )

    weight_count = min(
        len(weights),
        n
    )

    fig, ax = plt.subplots(
        figsize=(12, 3)
    )

    ax.plot(
        np.arange(weight_count),
        weights[:weight_count],
        label="Correntropy weight"
    )

    ax.set(
        title="Correntropy weights",
        xlabel="Индекс отсчёта",
        ylabel="Вес измерения"
    )

    ax.set_ylim(
        -0.03,
        1.03
    )

    ax.grid(
        True,
        alpha=0.25
    )

    ax.legend()

    fig.tight_layout()
    fig.savefig(weight_path, dpi=150)
    plt.close(fig)


def plot_metric_vs_rate(
    summary_csv,
    output_dir
):
    df = pd.read_csv(summary_csv)

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for metric in [
        "RMSE",
        "MAE",
        "P95AE"
    ]:

        for outlier_type, part in df.groupby(
            "outlier_type"
        ):

            fig, ax = plt.subplots(
                figsize=(7, 4)
            )

            for method, mpart in part.groupby(
                "method"
            ):

                mpart = mpart.sort_values(
                    "outlier_rate"
                )

                ax.plot(
                    mpart["outlier_rate"] * 100,
                    mpart[metric],
                    marker="o",
                    label=method
                )

            ax.set(
                title=f"{metric}: {outlier_type}",
                xlabel="Выбросы, %",
                ylabel=metric
            )

            ax.grid(
                True,
                alpha=0.25
            )

            ax.legend()

            fig.tight_layout()

            fig.savefig(
                output_dir / (
                    f"{metric}_{outlier_type}.png"
                ),
                dpi=150
            )

            plt.close(fig)
