"""Reproduz o experimento de previsão diária a partir do CSV e da configuração.

Fluxo de leitura do programa: run() abre os preços, make_temporal_splits()
prepara as janelas, cada método prevê retornos, e metric_rows() reconstrói
os preços e calcula os erros. As classes abaixo contêm as onze redes.
Os três modelos com sufixo _lite implementam as variantes da dissertação.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import random
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib import pyplot as plt
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "analysis.yaml"
DEFAULT_OUTPUT = ROOT / "outputs" / "model_comparison"

MODEL_NAMES = (
    "persistence",
    "arima_1_0_0",
    "mlp",
    "rnn",
    "lstm",
    "gru",
    "tcn",
    "transformer",
    "informer_lite",
    "autoformer_lite",
    "fedformer_lite",
    "patchtst",
    "itransformer",
)


def load_config(path: Path) -> dict[str, Any]:
    """Lê o arquivo YAML com o caminho do CSV e o protocolo experimental."""
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise TypeError(f"Configuração inválida: esperado um objeto YAML em {path}.")
    return config


def load_prices(config: dict[str, Any]) -> tuple[pd.DatetimeIndex, list[str], np.ndarray]:
    """Devolve datas, nomes das ações e uma matriz de preços [pregão, ação]."""
    data_config = config["data"]
    csv_path = Path(data_config["path"])
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    if not csv_path.is_file():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {csv_path}")

    frame = pd.read_csv(
        csv_path,
        sep=data_config.get("delimiter", ","),
        decimal=data_config.get("decimal", "."),
        encoding=data_config.get("encoding", "utf-8"),
    )
    date_column = data_config["datetime_column"]
    if date_column not in frame.columns:
        raise ValueError(f"Coluna temporal '{date_column}' ausente em {csv_path}.")

    dates = pd.to_datetime(frame.pop(date_column), errors="coerce")
    if dates.isna().any():
        raise ValueError("A coluna temporal contém datas inválidas.")
    if dates.duplicated().any():
        raise ValueError("Há datas duplicadas; resolva-as antes da comparação.")

    targets = data_config.get("target_columns") or [
        column for column in frame.columns if column != date_column
    ]
    missing_columns = sorted(set(targets) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Colunas-alvo não encontradas: {missing_columns}")
    if not targets:
        raise ValueError("Nenhuma coluna de preço foi selecionada.")

    prices_frame = frame[targets].apply(pd.to_numeric, errors="coerce")
    if prices_frame.isna().any().any():
        missing = prices_frame.columns[prices_frame.isna().any()].tolist()
        raise ValueError(
            "Há preços ausentes ou não numéricos nas colunas "
            f"{missing}; o script não os imputa."
        )
    prices = prices_frame.to_numpy(dtype=np.float64)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Preços devem ser finitos e estritamente positivos.")

    order = np.argsort(dates.to_numpy())
    # A ordenação cronológica deve ser idêntica para todos os ativos.
    dates = pd.DatetimeIndex(dates.iloc[order])
    prices = prices[order]
    time_config = config.get("time_series", {})
    if time_config.get("start"):
        start = pd.Timestamp(time_config["start"])
        keep = dates >= start
        dates, prices = dates[keep], prices[keep]
    if time_config.get("end"):
        end = pd.Timestamp(time_config["end"])
        keep = dates <= end
        dates, prices = dates[keep], prices[keep]
    return dates, list(targets), prices


def make_temporal_splits(
    prices: np.ndarray,
    dates: pd.DatetimeIndex,
    lookback: int,
    train_fraction: float,
    validation_fraction: float,
) -> dict[str, Any]:
    """Forma as partições pela data do alvo e padroniza com parâmetros do treino."""
    if len(dates) != len(prices):
        raise ValueError("A quantidade de datas deve corresponder às linhas de preços.")
    if prices.ndim != 2 or len(prices) < lookback + 20:
        raise ValueError("A série é curta demais para a janela e as partições definidas.")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction deve estar entre 0 e 1.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction deve estar entre 0 e 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Treino e validação devem deixar observações para teste.")

    # O retorno de índice i corresponde ao movimento entre os preços i e i+1.
    returns = np.diff(np.log(prices), axis=0)
    n_returns = len(returns)
    train_end = int(n_returns * train_fraction)
    validation_end = int(n_returns * (train_fraction + validation_fraction))
    if train_end <= lookback or validation_end <= train_end or validation_end >= n_returns:
        raise ValueError("A janela configurada não cabe nas partições temporais.")

    scaler = StandardScaler()
    scaler.fit(returns[:train_end])
    scaled_returns = scaler.transform(returns).astype(np.float32)

    def samples(indices: range) -> tuple[np.ndarray, np.ndarray]:
        # A fatia exclui index. O alvo desse índice corresponde ao pregão seguinte.
        # No protocolo principal cada entrada tem 20 linhas (tempo) e 10 colunas.
        inputs = np.stack(
            [scaled_returns[index - lookback : index] for index in indices]
        )
        targets = np.stack([scaled_returns[index] for index in indices])
        return inputs, targets

    train_indices = range(lookback, train_end)
    validation_indices = range(train_end, validation_end)
    test_indices = np.arange(validation_end, n_returns)
    train_x, train_y = samples(train_indices)
    validation_x, validation_y = samples(validation_indices)
    test_x, _ = samples(range(validation_end, n_returns))

    return {
        "returns": returns,
        "scaler": scaler,
        "train_x": train_x,
        "train_y": train_y,
        "validation_x": validation_x,
        "validation_y": validation_y,
        "test_x": test_x,
        "test_indices": test_indices,
        "train_end": train_end,
        "validation_end": validation_end,
        "test_dates": dates[1:][test_indices],
        "anchor_prices": prices[test_indices],
        "actual_prices": prices[test_indices + 1],
    }


class CausalBlock(nn.Module):
    """Bloco residual com duas convoluções temporais dilatadas."""
    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        super().__init__()
        padding = 2 * dilation
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=3, padding=padding, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=3, padding=padding, dilation=dilation
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        self.dropout = nn.Dropout(0.1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        # O corte após cada convolução impede a utilização de instantes futuros.
        length = values.shape[-1]
        hidden = F.gelu(self.conv1(values)[..., :length])
        hidden = self.dropout(hidden)
        hidden = F.gelu(self.conv2(hidden)[..., :length])
        return F.gelu(hidden + self.skip(values))


class ProbSparseAttention(nn.Module):
    """Atenção esparsa do Informer-lite com amostra determinística de chaves."""

    def __init__(self, width: int, heads: int = 4, factor: int = 3) -> None:
        super().__init__()
        self.width = width
        self.heads = heads
        self.head_width = width // heads
        self.factor = factor
        self.qkv = nn.Linear(width, width * 3)
        self.output = nn.Linear(width, width)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, length, _ = values.shape
        qkv = self.qkv(values).view(batch, length, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        sample_count = min(length, max(1, self.factor * math.ceil(math.log(length + 1))))
        sample_indices = torch.linspace(
            0, length - 1, steps=sample_count, device=values.device
        ).long()
        sampled_keys = key[:, :, sample_indices, :]
        # A diferença entre o maior escore e a média seleciona as consultas
        # para as quais a atenção será calculada contra todas as chaves.
        sampled_scores = torch.matmul(query, sampled_keys.transpose(-2, -1))
        sparsity = sampled_scores.amax(dim=-1) - sampled_scores.mean(dim=-1)
        selected_count = sample_count
        selected_indices = sparsity.topk(selected_count, dim=-1).indices
        selected_query = query.gather(
            2,
            selected_indices.unsqueeze(-1).expand(-1, -1, -1, self.head_width),
        )
        scores = torch.matmul(selected_query, key.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_width)
        selected_context = torch.matmul(scores.softmax(dim=-1), value)
        context = value.mean(dim=2, keepdim=True).expand(
            -1, -1, length, -1
        ).clone()
        context.scatter_(
            2,
            selected_indices.unsqueeze(-1).expand(-1, -1, -1, self.head_width),
            selected_context,
        )
        context = context.transpose(1, 2).reshape(batch, length, self.width)
        return self.output(context)


class SparseEncoderLayer(nn.Module):
    """Combina atenção esparsa, projeção não linear e conexões residuais."""
    def __init__(self, width: int = 32, heads: int = 4) -> None:
        super().__init__()
        self.attention = ProbSparseAttention(width, heads)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width * 2, width),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = self.norm1(values + self.attention(values))
        return self.norm2(values + self.feedforward(values))


def transformer_encoder(width: int = 32, heads: int = 4) -> nn.TransformerEncoder:
    """Cria as duas camadas de codificação usadas pelos modelos de atenção."""
    layer = nn.TransformerEncoderLayer(
        d_model=width,
        nhead=heads,
        dim_feedforward=width * 2,
        dropout=0.1,
        activation="gelu",
        batch_first=True,
        norm_first=False,
    )
    return nn.TransformerEncoder(layer, num_layers=2)


class ForecastModel(nn.Module):
    """Constrói uma rede com o nome fornecido pelo YAML.

    forward() recebe [lote, tempo, ação] e devolve, para cada item do lote,
    um retorno padronizado por ação. A persistência e o ARIMA são calculados
    diretamente em run() e predict_arima().
    """
    def __init__(self, name: str, lookback: int, features: int) -> None:
        super().__init__()
        width = 32
        self.name = name
        self.lookback = lookback
        self.features = features

        if name == "mlp":
            self.network = nn.Sequential(
                nn.Flatten(),
                nn.Linear(lookback * features, 64),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(64, features),
            )
        elif name in {"rnn", "lstm", "gru"}:
            recurrent = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[name]
            self.recurrent = recurrent(
                input_size=features, hidden_size=width, batch_first=True
            )
            self.head = nn.Linear(width, features)
        elif name == "tcn":
            self.tcn = nn.Sequential(
                CausalBlock(features, width, dilation=1),
                CausalBlock(width, width, dilation=2),
                CausalBlock(width, width, dilation=4),
            )
            self.head = nn.Linear(width, features)
        elif name == "transformer":
            self.embedding = nn.Linear(features, width)
            self.position = nn.Parameter(torch.randn(1, lookback, width) * 0.02)
            self.encoder = transformer_encoder(width)
            self.head = nn.Linear(width, features)
        elif name == "informer_lite":
            self.embedding = nn.Linear(features, width)
            self.position = nn.Parameter(torch.randn(1, lookback, width) * 0.02)
            self.encoder = nn.ModuleList(
                [SparseEncoderLayer(width), SparseEncoderLayer(width)]
            )
            self.head = nn.Linear(width, features)
        elif name == "autoformer_lite":
            self.embedding = nn.Linear(features, width)
            self.position = nn.Parameter(torch.randn(1, lookback, width) * 0.02)
            self.encoder = transformer_encoder(width)
            self.head = nn.Linear(width, features)
        elif name == "fedformer_lite":
            modes = min(8, lookback // 2 + 1)
            self.embedding = nn.Linear(features, width)
            self.real_weights = nn.Parameter(torch.randn(modes, width, width) / width)
            self.imag_weights = nn.Parameter(torch.randn(modes, width, width) / width)
            self.norm = nn.LayerNorm(width)
            self.head = nn.Linear(width, features)
            self.modes = modes
        elif name == "patchtst":
            self.patch_size = 5
            if lookback % self.patch_size:
                raise ValueError("PatchTST exige lookback divisível por 5.")
            self.patch_count = lookback // self.patch_size
            self.patch_embedding = nn.Linear(self.patch_size, width)
            self.encoder = transformer_encoder(width)
            self.head = nn.Linear(self.patch_count * width, 1)
        elif name == "itransformer":
            self.variable_embedding = nn.Linear(lookback, width)
            self.encoder = transformer_encoder(width)
            self.head = nn.Linear(width, 1)
        else:
            raise ValueError(f"Modelo neural não reconhecido: {name}")

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        # A MLP concatena as entradas. As recorrentes leem a sequência de
        # pregões e decodificam o último estado para obter as dez previsões.
        if self.name == "mlp":
            return self.network(values)
        if self.name in {"rnn", "lstm", "gru"}:
            sequence, _ = self.recurrent(values)
            return self.head(sequence[:, -1])
        if self.name == "tcn":
            # Conv1d exige a ordem [lote, canais/ações, tempo].
            return self.head(self.tcn(values.transpose(1, 2))[:, :, -1])
        if self.name == "transformer":
            # Cada token representa um dia contendo os retornos de todas as ações.
            hidden = self.encoder(self.embedding(values) + self.position)
            return self.head(hidden[:, -1])
        if self.name == "informer_lite":
            hidden = self.embedding(values) + self.position
            for layer in self.encoder:
                hidden = layer(hidden)
            return self.head(hidden[:, -1])
        if self.name == "autoformer_lite":
            # A média móvel de cinco retornos define a tendência local dentro
            # da janela. A atenção modela o resíduo e a tendência é extrapolada.
            temporal = values.transpose(1, 2)
            padded = F.pad(temporal, (2, 2), mode="replicate")
            trend = F.avg_pool1d(padded, kernel_size=5, stride=1).transpose(1, 2)
            seasonal = values - trend
            hidden = self.encoder(self.embedding(seasonal) + self.position)
            trend_forecast = trend[:, -1] + trend[:, -1] - trend[:, -2]
            return self.head(hidden[:, -1]) + trend_forecast
        if self.name == "fedformer_lite":
            # No domínio de Fourier, aprendem-se projeções sobre modos de baixa
            # frequência. A transformação inversa reconstrói a dimensão temporal.
            hidden = self.embedding(values)
            spectrum = torch.fft.rfft(hidden, dim=1, norm="ortho")
            count = min(self.modes, spectrum.shape[1])
            low_modes = spectrum[:, :count]
            real = torch.einsum(
                "bmd,mdh->bmh", low_modes.real, self.real_weights[:count]
            ) - torch.einsum(
                "bmd,mdh->bmh", low_modes.imag, self.imag_weights[:count]
            )
            imag = torch.einsum(
                "bmd,mdh->bmh", low_modes.real, self.imag_weights[:count]
            ) + torch.einsum(
                "bmd,mdh->bmh", low_modes.imag, self.real_weights[:count]
            )
            filtered = torch.zeros_like(spectrum)
            filtered[:, :count] = torch.complex(real, imag)
            temporal = torch.fft.irfft(
                filtered, n=self.lookback, dim=1, norm="ortho"
            )
            hidden = self.norm(hidden + temporal)
            return self.head(hidden[:, -1])
        if self.name == "patchtst":
            # Cada ação é dividida em quatro trechos de cinco retornos no
            # protocolo principal. Os ativos compartilham os pesos do codificador.
            batch = values.shape[0]
            patches = values.transpose(1, 2).reshape(
                batch * self.features, self.patch_count, self.patch_size
            )
            hidden = self.encoder(self.patch_embedding(patches))
            prediction = self.head(hidden.flatten(start_dim=1))
            return prediction.reshape(batch, self.features)
        if self.name == "itransformer":
            # Cada token contém a história de uma ação. A atenção relaciona ações.
            variables = self.variable_embedding(values.transpose(1, 2))
            hidden = self.encoder(variables)
            return self.head(hidden).squeeze(-1)
        raise RuntimeError(f"Ramo forward ausente para {self.name}")


def seed_everything(seed: int) -> None:
    """Reinicia os geradores antes da construção de cada rede da comparação."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_neural_model(
    name: str,
    split: dict[str, Any],
    lookback: int,
    config: dict[str, Any],
    device: torch.device,
    history: list[dict[str, Any]] | None = None,
) -> tuple[ForecastModel, float, int]:
    """Otimiza a rede com AdamW e restaura os pesos de menor MSE de validação.

    Se history for uma lista, acrescenta uma linha por época. O MSE de treino
    usa os lotes durante o ajuste (ponderados pelo número de janelas); o MSE
    de validação usa a partição completa ao final da época, com dropout inativo.
    O conjunto de teste não participa do ajuste ou da escolha da época.
    """
    seed_everything(int(config["analysis"]["random_seed"]))
    model = ForecastModel(name, lookback, split["train_y"].shape[1]).to(device)
    train_set = TensorDataset(
        torch.from_numpy(split["train_x"]),
        torch.from_numpy(split["train_y"]),
    )
    validation_x = torch.from_numpy(split["validation_x"]).to(device)
    validation_y = torch.from_numpy(split["validation_y"]).to(device)
    loader = DataLoader(
        train_set,
        batch_size=int(config["analysis"]["batch_size"]),
        shuffle=False,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["analysis"]["learning_rate"]),
        weight_decay=1e-4,
    )
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale_epochs = 0
    patience = int(config["analysis"]["patience"])
    max_epochs = int(config["analysis"]["epochs"])
    start = time.perf_counter()

    for epoch in range(max_epochs):
        model.train()
        total_batch_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if history is not None:
                total_batch_loss += loss.detach().item() * batch_y.shape[0]

        model.eval()
        with torch.no_grad():
            validation_loss = F.mse_loss(model(validation_x), validation_y).item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            stale_epochs = 0
        else:
            stale_epochs += 1

        if history is not None:
            history.append({
                "model": name,
                "epoch": epoch + 1,
                "train_mse": total_batch_loss / len(train_set),
                "validation_mse": validation_loss,
                "running_best_epoch": best_epoch,
            })
        if stale_epochs > 0 and stale_epochs >= patience:
            break

    if best_state is None:
        raise RuntimeError(f"Treinamento não produziu estado válido para {name}.")
    model.load_state_dict(best_state)
    return model, time.perf_counter() - start, best_epoch


def predict_arima(
    returns: np.ndarray,
    split: dict[str, Any],
) -> tuple[np.ndarray, float, float]:
    """Ajusta um AR(1) aos retornos de cada ação e avança um pregão por vez."""
    train_end = split["train_end"]
    validation_end = split["validation_end"]
    test_indices = split["test_indices"]
    predictions = np.empty((len(test_indices), returns.shape[1]), dtype=np.float64)
    training_start = time.perf_counter()
    fitted_models = []
    for column in range(returns.shape[1]):
        fitted = ARIMA(returns[:train_end, column], order=(1, 0, 0)).fit()
        if validation_end > train_end:
            # Atualiza o estado com os retornos já conhecidos na data da previsão,
            # mantendo os parâmetros estimados exclusivamente no treino.
            fitted = fitted.append(
                returns[train_end:validation_end, column], refit=False
            )
        fitted_models.append(fitted)
    training_seconds = time.perf_counter() - training_start

    inference_start = time.perf_counter()
    for column, fitted in enumerate(fitted_models):
        for row, index in enumerate(test_indices):
            predictions[row, column] = float(np.asarray(fitted.forecast(1))[0])
            fitted = fitted.append([returns[index, column]], refit=False)
    inference_seconds = time.perf_counter() - inference_start
    return predictions, training_seconds, inference_seconds


def metric_rows(
    model_name: str,
    predictions: np.ndarray,
    split: dict[str, Any],
    tickers: list[str],
    training_seconds: float,
    inference_seconds: float,
    best_epoch: int | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Converte retornos em preços, avalia cada ativo e calcula a média macro."""
    actual = split["actual_prices"]
    anchors = split["anchor_prices"]
    predicted_prices = anchors * np.exp(predictions)
    per_ticker: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for column, ticker in enumerate(tickers):
        errors = predicted_prices[:, column] - actual[:, column]
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors**2)))
        mape = float(
            np.mean(np.abs(errors / actual[:, column])) * 100.0
        )
        per_ticker.append(
            {
                "model": model_name,
                "ticker": ticker,
                "mae": mae,
                "rmse": rmse,
                "mape_percent": mape,
                "training_seconds": training_seconds,
                "inference_seconds": inference_seconds,
                "best_epoch": best_epoch,
            }
        )
        for row, date in enumerate(split["test_dates"]):
            prediction_rows.append(
                {
                    "model": model_name,
                    "date": date,
                    "ticker": ticker,
                    "actual_price": float(actual[row, column]),
                    "predicted_price": float(predicted_prices[row, column]),
                    "actual_log_return": float(
                        split["returns"][split["test_indices"][row], column]
                    ),
                    "predicted_log_return": float(predictions[row, column]),
                }
            )
    summary = {
        # No RMSE, a raiz é tomada por ativo antes da média entre os ativos.
        "model": model_name,
        "mae_macro": float(np.mean([row["mae"] for row in per_ticker])),
        "rmse_macro": float(np.mean([row["rmse"] for row in per_ticker])),
        "mape_macro_percent": float(
            np.mean([row["mape_percent"] for row in per_ticker])
        ),
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "best_epoch": best_epoch,
    }
    return summary, per_ticker, prediction_rows


def save_metric_plot(summary: pd.DataFrame, output_path: Path) -> None:
    """Salva o painel de três métricas e tempo usando a mesma execução dos CSVs."""
    metrics = (
        ("mae_macro", "MAE macro por ticker"),
        ("rmse_macro", "RMSE macro por ticker"),
        ("mape_macro_percent", "MAPE macro (%)"),
        ("training_seconds", "Tempo de treinamento (s)"),
    )
    figure, axes = plt.subplots(1, len(metrics), figsize=(18, 7))
    for axis, (column, title) in zip(axes, metrics, strict=True):
        ordered = summary.sort_values(column, ascending=False)
        axis.barh(ordered["model"], ordered[column], color="#3977a8")
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", labelsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def cpu_model_name() -> str:
    """Identifica o processador para contextualizar os tempos medidos."""
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def run(config_path: Path, output_dir: Path, device_name: str | None = None) -> None:
    """Executa os métodos na configuração fornecida e exporta os resultados."""
    run_started = datetime.now(timezone.utc)
    config = load_config(config_path)
    dates, tickers, prices = load_prices(config)
    analysis = config["analysis"]
    if int(analysis.get("horizon", 1)) != 1:
        raise ValueError("Esta implementação compara previsões de um pregão à frente.")
    lookback = int(analysis["lookback"])
    split = make_temporal_splits(
        prices,
        dates,
        lookback,
        float(analysis["train_fraction"]),
        float(analysis["validation_fraction"]),
    )
    selected_models = analysis.get("models") or list(MODEL_NAMES)
    unknown_models = sorted(set(selected_models) - set(MODEL_NAMES))
    if unknown_models:
        raise ValueError(f"Modelos não implementados: {unknown_models}")
    if not selected_models:
        raise ValueError("A lista de modelos está vazia.")
    output_dir.mkdir(parents=True, exist_ok=True)
    # A opção de linha de comando tem precedência. A configuração principal
    # fixa CPU para que uma GPU disponível não mude o experimento de referência.
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name or analysis.get("device", default_device))
    torch.set_num_threads(int(analysis.get("torch_num_threads", 1)))

    summary_rows: list[dict[str, Any]] = []
    ticker_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    training_history: list[dict[str, Any]] = []
    training_summary: dict[str, dict[str, Any]] = {}
    test_x = torch.from_numpy(split["test_x"]).to(device)

    for name in selected_models:
        print(f"Executando {name}...")
        if name == "persistence":
            # Retorno previsto zero mantém o preço de fechamento mais recente.
            predictions = np.zeros(
                (len(split["test_indices"]), len(tickers)), dtype=np.float64
            )
            training_seconds = 0.0
            inference_seconds = 0.0
            best_epoch = None
        elif name == "arima_1_0_0":
            predictions, training_seconds, inference_seconds = predict_arima(
                split["returns"], split
            )
            best_epoch = None
        else:
            model, training_seconds, best_epoch = train_neural_model(
                name, split, lookback, config, device, training_history
            )
            training_summary[name] = {
                "best_epoch": best_epoch,
                "last_epoch": training_history[-1]["epoch"],
                "trainable_parameters": sum(
                    parameter.numel() for parameter in model.parameters()
                    if parameter.requires_grad
                ),
            }
            model.eval()
            start = time.perf_counter()
            with torch.no_grad():
                scaled_predictions = model(test_x).cpu().numpy()
            inference_seconds = time.perf_counter() - start
            predictions = split["scaler"].inverse_transform(scaled_predictions)

        summary, per_ticker, rows = metric_rows(
            name,
            predictions,
            split,
            tickers,
            training_seconds,
            inference_seconds,
            best_epoch,
        )
        summary_rows.append(summary)
        ticker_rows.extend(per_ticker)
        prediction_rows.extend(rows)
        print(
            f"  MAE macro={summary['mae_macro']:.6f}, "
            f"RMSE macro={summary['rmse_macro']:.6f}, "
            f"MAPE macro={summary['mape_macro_percent']:.3f}%"
        )

    summary_frame = pd.DataFrame(summary_rows).sort_values("mae_macro")
    ticker_frame = pd.DataFrame(ticker_rows).sort_values(["model", "ticker"])
    prediction_frame = pd.DataFrame(prediction_rows).sort_values(
        ["date", "model", "ticker"]
    )
    summary_frame.to_csv(output_dir / "model_metrics.csv", index=False)
    ticker_frame.to_csv(output_dir / "per_ticker_metrics.csv", index=False)
    prediction_frame.to_csv(output_dir / "predictions.csv", index=False)
    history_columns = ["model", "epoch", "train_mse", "validation_mse", "running_best_epoch"]
    pd.DataFrame(training_history, columns=history_columns).to_csv(
        output_dir / "training_history.csv", index=False
    )
    save_metric_plot(summary_frame, output_dir / "model_comparison.png")
    # As assinaturas SHA-256 permitem reconhecer o mesmo código, configuração
    # e CSV mesmo quando são copiados para outro computador ou diretório.
    data_path = ROOT / config["data"]["path"]
    tracked_files = {
        "dados": data_path,
        "configuracao": config_path,
        "compare_models.py": Path(__file__),
        "plot_model_comparison.py": ROOT / "scripts/plot_model_comparison.py",
    }
    dependencies = ("numpy", "pandas", "scipy", "matplotlib", "PyYAML",
                    "scikit-learn", "statsmodels", "torch")
    metadata = {
        "run_started_utc": run_started.isoformat(),
        "configuration": config,
        "selected_models": selected_models,
        "sha256": {
            label: hashlib.sha256(path.read_bytes()).hexdigest()
            for label, path in tracked_files.items()
        },
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(), "release": platform.release(),
            "architecture": platform.machine(), "cpu": cpu_model_name(),
            "packages": {package: version(package) for package in dependencies},
            "torch_num_threads": torch.get_num_threads(),
            "device": str(device),
        },
        "neural_training": {
            "optimizer": "AdamW", "weight_decay": 1e-4,
            "clip_grad_norm": 1.0, "selection": "menor MSE de validação",
            "by_model": training_summary,
        },
        "split_counts": {
            "returns": len(split["returns"]),
            "training_returns": split["train_end"],
            "training_windows": len(split["train_x"]),
            "validation_windows": len(split["validation_x"]),
            "test_windows": len(split["test_x"]),
        },
        "data_file": str(Path(config["data"]["path"])),
        "rows": len(prices),
        "tickers": tickers,
        "date_start": dates.min().date().isoformat(),
        "date_end": dates.max().date().isoformat(),
        "lookback_trading_days": lookback,
        "forecast_horizon_trading_days": 1,
        "train_fraction": float(analysis["train_fraction"]),
        "validation_fraction": float(analysis["validation_fraction"]),
        "test_fraction": round(
            1.0
            - float(analysis["train_fraction"])
            - float(analysis["validation_fraction"]),
            10,
        ),
        "test_start": pd.Timestamp(split["test_dates"][0]).date().isoformat(),
        "test_end": pd.Timestamp(split["test_dates"][-1]).date().isoformat(),
        "target": "retorno logarítmico do pregão seguinte, reconvertido em preço ajustado",
        "metrics": ["MAE", "RMSE", "MAPE"],
        "device": str(device),
        "torch_version": torch.__version__,
        "random_seed": int(analysis["random_seed"]),
        "notes": [
            "A divisão e os lotes de treinamento respeitam a ordem das datas.",
            "A média e o desvio padrão são estimados somente nos retornos do treino.",
            "model_metrics.csv contém a média simples das métricas individuais por ação.",
            "Informer-lite, Autoformer-lite e FEDformer-lite são protótipos simplificados.",
            "Os preços diários são os do CSV arquivado do estudo, atribuído ao Yahoo Finance.",
            "Na persistência, os tempos atribuídos são zero. No ARIMA, a inferência inclui a atualização sequencial. As redes realizam inferência em lote.",
        ],
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nResultados gravados em: {output_dir}")
    print(summary_frame.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compara baselines e arquiteturas de previsão temporal."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=None,
        help="Substitui o dispositivo do YAML. O protocolo principal usa CPU.",
    )
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    run(config_path, output_dir, args.device)


if __name__ == "__main__":
    main()
