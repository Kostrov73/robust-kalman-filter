
import numpy as np


class ThermalModel:

    def __init__(
        self,
        a,
        b,
        c,
        d,
        q,
        r
    ):
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)
        self.d = float(d)

        self.q = float(q)
        self.r = float(r)

    @classmethod
    def fit(
        cls,
        train_profiles,
        q_floor=1e-6,
        r_to_q_ratio=0.25
    ):
        X_rows = []
        y_rows = []

        for profile in train_profiles.values():

            t = profile["temperature"]
            tc = profile["coolant"]
            pp = profile["p_proxy"]

            X = np.column_stack([
                t[:-1],
                tc[:-1],
                pp[:-1],
                np.ones(len(t) - 1)
            ])

            X_rows.append(X)
            y_rows.append(t[1:])

        X = np.vstack(X_rows)
        y = np.concatenate(y_rows)

        beta, *_ = np.linalg.lstsq(
            X, y, rcond=None
        )

        residual = y - X @ beta

        # Эвристическая оценка масштаба
        # процессного шума.
        q = max(
            float(np.mean(residual ** 2)),
            q_floor
        )

        # R задаётся как конфигурационное
        # отношение к Q, а не идентифицируется
        # независимо по этим данным.
        r = max(
            r_to_q_ratio * q,
            q_floor
        )

        return cls(
            *beta,
            q=q,
            r=r
        )

    def predict(
        self,
        estimate,
        coolant,
        p_proxy
    ):
        return (
            self.a * estimate
            + self.b * coolant
            + self.c * p_proxy
            + self.d
        )

    def to_dict(self):
        return {
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "d": self.d,
            "Q_heuristic": self.q,
            "R_configured": self.r
        }
