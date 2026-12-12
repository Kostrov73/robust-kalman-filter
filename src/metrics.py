
import numpy as np


def calculate_metrics(reference, estimate):

    reference = np.asarray(
        reference,
        dtype=float
    )

    estimate = np.asarray(
        estimate,
        dtype=float
    )

    error = estimate - reference

    absolute = np.abs(error)

    return {
        "RMSE": float(
            np.sqrt(np.mean(error ** 2))
        ),

        "MAE": float(
            np.mean(absolute)
        ),

        "MedAE": float(
            np.median(absolute)
        ),

        "P95AE": float(
            np.percentile(absolute, 95)
        ),

        "MaxAE": float(
            np.max(absolute)
        )
    }
