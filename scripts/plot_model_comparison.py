"""Gera os gráficos da dissertação a partir dos CSVs de uma mesma execução.

Os painéis seguem a ordem alfabética das ações. O arquivo panel_tickers.csv
identifica a ação de cada painel para conferir sua legenda no documento.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "outputs" / "model_comparison"

MODEL_LABELS = {
    "persistence": "Persistência",
    "arima_1_0_0": "ARIMA(1,0,0)",
    "mlp": "MLP",
    "rnn": "RNN",
    "lstm": "LSTM",
    "gru": "GRU",
    "tcn": "TCN",
    "transformer": "Transformer",
    "informer_lite": "Informer-lite",
    "autoformer_lite": "Autoformer-lite",
    "fedformer_lite": "FEDformer-lite",
    "patchtst": "PatchTST",
    "itransformer": "iTransformer",
}

PREDICTION_COLUMNS = {
    "model",
    "date",
    "ticker",
    "actual_price",
    "predicted_price",
}
METRIC_COLUMNS = {"model", "ticker", "mae", "rmse", "mape_percent"}


def _read_inputs(
    predictions_path: Path, metrics_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Confere o formato e a correspondência entre previsões e métricas."""
    predictions = pd.read_csv(predictions_path)
    metrics = pd.read_csv(metrics_path)
    missing_predictions = PREDICTION_COLUMNS - set(predictions.columns)
    missing_metrics = METRIC_COLUMNS - set(metrics.columns)
    if missing_predictions:
        raise ValueError(
            f"Colunas ausentes em {predictions_path}: {sorted(missing_predictions)}"
        )
    if missing_metrics:
        raise ValueError(
            f"Colunas ausentes em {metrics_path}: {sorted(missing_metrics)}"
        )
    if predictions.empty or metrics.empty:
        raise ValueError("Os arquivos de previsões e métricas não podem estar vazios.")

    predictions["date"] = pd.to_datetime(predictions["date"], errors="raise")
    numeric_columns = ["actual_price", "predicted_price"]
    predictions[numeric_columns] = predictions[numeric_columns].apply(
        pd.to_numeric, errors="raise"
    )
    metrics[["mae", "rmse", "mape_percent"]] = metrics[
        ["mae", "rmse", "mape_percent"]
    ].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(predictions[numeric_columns].to_numpy()).all():
        raise ValueError("As previsões contêm valores não finitos.")
    if not np.isfinite(metrics[["mae", "rmse", "mape_percent"]].to_numpy()).all():
        raise ValueError("As métricas contêm valores não finitos.")

    key_columns = ["model", "ticker", "date"]
    if predictions.duplicated(key_columns).any():
        raise ValueError("Há mais de uma previsão para o mesmo modelo, ativo e data.")
    actual_counts = predictions.groupby(["ticker", "date"])["actual_price"].nunique()
    if (actual_counts != 1).any():
        raise ValueError("O preço real diverge entre modelos para o mesmo ativo e data.")

    tickers = sorted(predictions["ticker"].astype(str).unique())
    models = list(dict.fromkeys(metrics["model"].astype(str)))
    absent = set(predictions["model"].astype(str)) - set(models)
    if absent:
        raise ValueError(f"Modelos das previsões sem métricas correspondentes: {sorted(absent)}")
    return predictions, metrics, tickers, models


def _model_label(model: str) -> str:
    return MODEL_LABELS.get(model, model.replace("_", " ").title())


def _make_forecast_panel(
    axis: Axes,
    frame: pd.DataFrame,
    ticker: str,
    models: list[str],
    colors: dict[str, Any],
    *,
    show_legend: bool,
) -> list[Line2D]:
    """Desenha preços observados e as 13 previsões de um mesmo ativo."""
    ticker_frame = frame.loc[frame["ticker"] == ticker].sort_values("date")
    actual = ticker_frame.drop_duplicates("date")
    handles = [
        axis.plot(
            actual["date"],
            actual["actual_price"],
            color="#161616",
            linewidth=2.2,
            label="Real",
            zorder=5,
        )[0]
    ]
    for model in models:
        model_frame = ticker_frame.loc[ticker_frame["model"] == model]
        handles.append(
            axis.plot(
                model_frame["date"],
                model_frame["predicted_price"],
                color=colors[model],
                linewidth=1.05,
                alpha=0.82,
                label=_model_label(model),
            )[0]
        )
    axis.set_title(ticker)
    axis.set_ylabel("Preço ajustado")
    axis.grid(True, alpha=0.22)
    axis.tick_params(axis="x", rotation=25, labelsize=8)
    if show_legend:
        axis.legend(handles=handles, ncol=4, fontsize=8, loc="upper left")
    return handles


def _save_ticker_forecasts(
    predictions: pd.DataFrame,
    tickers: list[str],
    models: list[str],
    output_dir: Path,
) -> list[Path]:
    """Cria uma figura por ação e depois painéis em grupos de quatro ativos."""
    individual_dir = output_dir / "ticker_forecasts"
    individual_dir.mkdir(parents=True, exist_ok=True)
    palette = plt.get_cmap("tab20")
    colors = {model: palette(index % 20) for index, model in enumerate(models)}
    individual_paths: list[Path] = []

    for ticker in tickers:
        figure, axis = plt.subplots(figsize=(13, 6.5))
        _make_forecast_panel(
            axis, predictions, ticker, models, colors, show_legend=True
        )
        axis.set_xlabel("Data")
        figure.tight_layout()
        path = individual_dir / f"{ticker.replace('/', '_')}.png"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        individual_paths.append(path)

    panel_rows = []
    for sheet_number, start in enumerate(range(0, len(tickers), 4), start=1):
        sheet_tickers = tickers[start : start + 4]
        sheet_file = f"forecast_comparison_{sheet_number:02d}.png"
        for panel, ticker in enumerate(sheet_tickers, start=1):
            panel_rows.append({"figure": sheet_file, "panel": panel, "ticker": ticker})
        figure, axes = plt.subplots(2, 2, figsize=(17, 11), sharex=True)
        handles: list[Line2D] = []
        for axis, ticker in zip(axes.flat, sheet_tickers):
            handles = _make_forecast_panel(
                axis, predictions, ticker, models, colors, show_legend=False
            )
            axis.set_xlabel("Data")
        for axis in axes.flat[len(sheet_tickers) :]:
            axis.set_visible(False)
        figure.legend(
            handles=handles,
            labels=["Real", *(_model_label(model) for model in models)],
            loc="lower center",
            ncol=7,
            fontsize=9,
            frameon=False,
        )
        figure.tight_layout(rect=(0, 0.09, 1, 1))
        figure.savefig(
            output_dir / sheet_file,
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(figure)
    pd.DataFrame(panel_rows).to_csv(output_dir / "panel_tickers.csv", index=False)
    return individual_paths


def _save_metric_heatmaps(
    metrics: pd.DataFrame,
    tickers: list[str],
    models: list[str],
    output_path: Path,
) -> None:
    """Cada célula mostra o erro de um modelo (linha) para uma ação (coluna)."""
    columns = [
        ("mae", "MAE por ação"),
        ("rmse", "RMSE por ação"),
        ("mape_percent", "MAPE por ação (%)"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(20, 10), constrained_layout=True)
    for axis, (column, title) in zip(axes, columns, strict=True):
        matrix = (
            metrics.pivot(index="model", columns="ticker", values=column)
            .reindex(index=models, columns=tickers)
        )
        image = axis.imshow(matrix.to_numpy(), aspect="auto", cmap="YlOrRd")
        axis.set_title(title)
        axis.set_xticks(range(len(tickers)), tickers, rotation=50, ha="right")
        axis.set_yticks(range(len(models)), [_model_label(m) for m in models])
        axis.tick_params(axis="y", labelsize=8)
        for row in range(len(models)):
            for col in range(len(tickers)):
                value = matrix.iloc[row, col]
                label = f"{value:.2f}"
                axis.text(col, row, label, ha="center", va="center", fontsize=6.5)
        figure.colorbar(image, ax=axis, shrink=0.72)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _save_mape_distributions(
    metrics: pd.DataFrame,
    models: list[str],
    output_path: Path,
) -> None:
    """Resume a variação do MAPE entre os dez ativos de cada método."""
    values = [
        metrics.loc[metrics["model"] == model, "mape_percent"].to_numpy()
        for model in models
    ]
    figure, axis = plt.subplots(figsize=(15, 7))
    boxplot = axis.boxplot(
        values,
        tick_labels=[_model_label(model) for model in models],
        patch_artist=True,
        showmeans=True,
    )
    palette = plt.get_cmap("tab20")
    for index, box in enumerate(boxplot["boxes"]):
        box.set_facecolor(palette(index % 20))
        box.set_alpha(0.65)
    axis.set_title("Distribuição do MAPE entre as dez ações por modelo")
    axis.set_ylabel("MAPE (%)")
    axis.tick_params(axis="x", rotation=40, labelsize=9)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def generate_plots(
    predictions_path: Path,
    metrics_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    """Lê previsões e métricas, chama os geradores e devolve os caminhos criados."""
    predictions, metrics, tickers, models = _read_inputs(
        predictions_path, metrics_path
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    ticker_paths = _save_ticker_forecasts(
        predictions, tickers, models, output_dir
    )
    heatmap_path = output_dir / "per_ticker_metric_heatmaps.png"
    mape_path = output_dir / "mape_model_distributions.png"
    _save_metric_heatmaps(metrics, tickers, models, heatmap_path)
    _save_mape_distributions(metrics, models, mape_path)
    return {
        "ticker_forecasts": ticker_paths[0].parent,
        "forecast_contact_sheets": output_dir,
        "metric_heatmaps": heatmap_path,
        "mape_distributions": mape_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gera gráficos de previsões e comparação de modelos."
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    results_dir = args.results_dir
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    generated = generate_plots(
        results_dir / "predictions.csv",
        results_dir / "per_ticker_metrics.csv",
        results_dir / "figures",
    )
    print(f"Gráficos gerados em: {results_dir / 'figures'}")
    for name, path in generated.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
