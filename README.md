# Dengue em 2024

Projeto da disciplina IN1119 (CIn/UFPE). Investigamos em quais
municípios a incidência de dengue em 2024 superou o esperado
com base no histórico de cada município.

A Parte 1, com a preparação dos dados e a análise exploratória, está em `analise_dengue.ipynb`.
A base cobre os 319 municípios com 100 mil habitantes ou mais no Censo 2022, de 2010 a 2025.

## Como rodar

Com Python 3.11 ou superior, na pasta do projeto:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab analise_dengue.ipynb
```

No Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # se bloquear: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -r requirements.txt
python -m jupyterlab analise_dengue.ipynb
```

No VS Code, abra o notebook e selecione o Python da `.venv`. Execute as células em ordem: os CSVs
preparados vão para `dados/processed/` e as figuras e tabelas para `resultados/`. A segunda célula
imprime o Python e as versões das bibliotecas; se o caminho não for o da `.venv`, troque o kernel.

## Dados

- `dados/infodengue/`: série semanal de cada município no InfoDengue, um CSV por código IBGE.
- `dados/referencia/municipios_censo2022.csv`: população do Censo 2022 (tabela 4709 do SIDRA), UF e região.

Os dois foram baixados em 23/11/2026 com `python baixar_dados.py`. O script só baixa as séries que
ainda não estão na pasta. O InfoDengue revisa as notificações, então um download novo pode mudar
um pouco os números.

## Testes

Conferem os cálculos principais e se o notebook reproduz os CSVs de `dados/processed/`:

```bash
python -m pytest -q
```
