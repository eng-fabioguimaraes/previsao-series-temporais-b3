from pathlib import Path

import pandas as pd
import pytest
from plot_model_comparison import generate_plots


def test_generate_plots_creates_forecasts_and_model_comparisons(
    tmp_path: Path,
) -> None:
    dates = pd.date_range("2026-01-01", periods=3, freq="B")
    predictions = pd.DataFrame(
        [
            {
                "model": model,
                "date": date,
                "ticker": ticker,
                "actual_price": 100 + date_index,
                "predicted_price": 100 + date_index + offset,
            }
            for ticker_index, ticker in enumerate(["AAA.SA", "BBB.SA"])
            for model_index, model in enumerate(["persistence", "mlp"])
            for date_index, date in enumerate(dates)
            for offset in [ticker_index + model_index / 10]
        ]
    )
    metrics = pd.DataFrame(
        [
            {
                "model": model,
                "ticker": ticker,
                "mae": ticker_index + model_index / 10 + 0.1,
                "rmse": ticker_index + model_index / 10 + 0.2,
                "mape_percent": ticker_index + model_index / 10 + 0.3,
            }
            for ticker_index, ticker in enumerate(["AAA.SA", "BBB.SA"])
            for model_index, model in enumerate(["persistence", "mlp"])
        ]
    )
    predictions_path = tmp_path / "predictions.csv"
    metrics_path = tmp_path / "metrics.csv"
    predictions.to_csv(predictions_path, index=False)
    metrics.to_csv(metrics_path, index=False)

    generated = generate_plots(
        predictions_path,
        metrics_path,
        tmp_path / "figures",
    )

    assert sorted(path.name for path in generated["ticker_forecasts"].glob("*.png")) == [
        "AAA.SA.png",
        "BBB.SA.png",
    ]
    assert (tmp_path / "figures" / "forecast_comparison_01.png").is_file()
    assert generated["metric_heatmaps"].is_file()
    assert generated["mape_distributions"].is_file()


def test_generate_plots_rejects_inconsistent_actual_prices(tmp_path: Path) -> None:
    predictions = pd.DataFrame(
        [
            ["persistence", "2026-01-01", "AAA.SA", 100.0, 100.0],
            ["mlp", "2026-01-01", "AAA.SA", 101.0, 100.5],
        ],
        columns=[
            "model",
            "date",
            "ticker",
            "actual_price",
            "predicted_price",
        ],
    )
    metrics = pd.DataFrame(
        [
            ["persistence", "AAA.SA", 0.0, 0.0, 0.0],
            ["mlp", "AAA.SA", 0.5, 0.5, 0.5],
        ],
        columns=["model", "ticker", "mae", "rmse", "mape_percent"],
    )
    predictions_path = tmp_path / "predictions.csv"
    metrics_path = tmp_path / "metrics.csv"
    predictions.to_csv(predictions_path, index=False)
    metrics.to_csv(metrics_path, index=False)

    with pytest.raises(ValueError, match="preço real diverge"):
        generate_plots(predictions_path, metrics_path, tmp_path / "figures")
