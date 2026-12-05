import numpy as np
import pandas as pd
import torch
from compare_models import (
    MODEL_NAMES,
    ForecastModel,
    make_temporal_splits,
)


def test_temporal_split_fits_scaler_on_train_only() -> None:
    rng = np.random.default_rng(42)
    prices = np.exp(np.cumsum(rng.normal(0, 0.01, size=(100, 3)), axis=0))
    split = make_temporal_splits(
        prices,
        pd.date_range("2024-01-01", periods=len(prices), freq="B"),
        lookback=10,
        train_fraction=0.6,
        validation_fraction=0.2,
    )

    assert split["train_x"].shape == (49, 10, 3)
    assert split["validation_x"].shape == (20, 10, 3)
    assert split["test_x"].shape == (20, 10, 3)
    np.testing.assert_allclose(
        split["scaler"].mean_,
        split["returns"][: split["train_end"]].mean(axis=0),
    )
    assert split["test_indices"][0] == split["validation_end"]


def test_all_models_return_one_forecast_per_ticker() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(42)
    inputs = torch.randn(2, 20, 10)

    for name in MODEL_NAMES:
        if name in {"persistence", "arima_1_0_0"}:
            continue
        model = ForecastModel(name, lookback=20, features=10)
        with torch.no_grad():
            output = model(inputs)
        assert output.shape == (2, 10), name
        assert torch.isfinite(output).all(), name
