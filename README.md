# Previsao de series temporais de acoes brasileiras

Projeto reproduzivel para comparar modelos de previsao de retornos diarios e
gerar graficos de previsoes e metricas para series de acoes brasileiras.

O repositorio disponibiliza o codigo, a configuracao experimental, testes e
figuras ilustrativas da execucao. **O CSV de precos nao esta incluido**: cada
usuario deve obter e guardar seus dados localmente. Assim, clonar este
repositorio nao publica dados de entrada nem garante a reproducao numerica das
figuras sem a mesma base original.

## Conteudo

- `scripts/compare_models.py`: treina e avalia 13 metodos, incluindo
  persistencia, ARIMA, MLP, RNN, LSTM, GRU, TCN, Transformer, variantes
  simplificadas inspiradas em Informer/Autoformer/FEDformer, PatchTST e
  iTransformer.
- `scripts/plot_model_comparison.py`: gera graficos a partir dos CSVs de
  previsoes e metricas.
- `config/analysis.yaml`: parametros e caminho esperado para os dados.
- `tests/`: testes do particionamento temporal, dos modelos e dos graficos.
- `figures/`: PNGs gerados em uma execucao anterior; graficos individuais por
  ativo ficam em `figures/ticker_forecasts/`.
- `inputs/data/README.md`: contrato esperado para o arquivo de dados local.

As variantes `*_lite` sao prototipos compactos para este experimento; nao sao
reimplementacoes integrais dos artigos originais. A configuracao principal usa
20 retornos anteriores para prever o retorno de um pregao a frente, divisao
cronologica treino/validacao/teste e normalizacao ajustada somente com o treino.

## Requisitos

- Python 3.11 ou superior
- PyTorch 2.15.0 (CPU neste exemplo; use o seletor oficial do PyTorch para CUDA
  ou outras plataformas)

### Criar ambiente

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-dev.txt
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r requirements-dev.txt
```

Consulte https://pytorch.org/get-started/locally/ para escolher a instalacao de
PyTorch apropriada ao seu sistema e hardware.

## Dados de entrada

Coloque o CSV em:

```text
inputs/data/acoes_brasileiras_top10_2anos.csv
```

O formato esperado e uma coluna `data` e uma coluna numerica de preco ajustado
por ativo, uma linha por pregao. As colunas de ativo podem ter nomes diferentes;
o programa usa todas as colunas restantes como series. Datas duplicadas,
precos ausentes, nao numericos, nao finitos ou nao positivos causam erro
explicito. O codigo nao imputa valores.

O caminho e a coluna de data podem ser alterados em `config/analysis.yaml`.
Para reproduzir os numeros da execucao ilustrada, e necessario obter a mesma
base e os mesmos parametros. Uma nova consulta de dados ou uma nova selecao de
ativos nao e equivalente a essa base historica.

## Executar

Na raiz do projeto, com o ambiente virtual ativado:

```bash
python scripts/compare_models.py --config config/analysis.yaml
```

Os resultados sao gravados em `outputs/model_comparison/`, incluindo metricas,
previsoes e metadados da execucao. Para gerar os graficos a partir desses
arquivos:

```bash
python scripts/plot_model_comparison.py --results-dir outputs/model_comparison
```

As figuras geradas ficam em `outputs/model_comparison/figures/`. A execucao pode
levar mais tempo em CPU, dependendo do equipamento.

## Testes

```bash
pytest
```

## Figuras ilustrativas

Painel comparativo de previsoes:

![Comparacao de previsoes](figures/forecast_comparison_01.png)

Erros por ativo e modelo:

![Mapa de calor das metricas](figures/per_ticker_metric_heatmaps.png)

As figuras sao artefatos de uma execucao especifica e nao devem ser
interpretadas como previsao atual, recomendacao financeira ou garantia de
desempenho futuro. Resultados dependem da amostra, periodo, configuracao e
inicializacao.

## Reprodutibilidade e limitacoes

- O particionamento e cronologico; janelas de treino nao sao embaralhadas.
- O escalonador e ajustado somente sobre retornos de treino.
- A janela e o horizonte podem ser alterados na configuracao; a janela padrao
  e de 20 pregoes e o horizonte e de um pregao.
- A comparacao implementa modelos compactos e criterios comuns, mas nao
  garante equivalencia computacional entre arquiteturas.
- Metricas de previsao nao avaliam rentabilidade de estrategia, custos de
  transacao, risco de carteira ou eficiencia de mercado.
- As figuras publicadas nao substituem a execucao dos scripts sobre os dados
  que o usuario tenha direito de utilizar.

## Dados e atribuicao

O CSV original foi deliberadamente mantido fora deste repositorio. Antes de
baixar ou redistribuir dados de mercado, verifique os termos do provedor. Este
repositorio nao concede direitos sobre dados de terceiros. O codigo e as
figuras sao publicados sem uma licenca de reutilizacao definida; consulte o
autor antes de reutiliza-los.
