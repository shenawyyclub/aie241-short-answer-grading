"""Compare predictions against the same human labels without rounding."""
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def metrics(actual, predicted):
    y = pd.Series(actual).reset_index(drop=True)
    p = pd.Series(predicted).reset_index(drop=True)
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": root_mean_squared_error(y, p),
        "Pearson_r": y.corr(p) if min(y.nunique(), p.nunique()) > 1 else None,
    }
