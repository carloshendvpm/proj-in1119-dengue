# Incidência de dengue em 2024 nos municípios brasileiros

Projeto da disciplina IN1119, Estatística Experimental do CIn/UFPE. A análise compara a incidência notificada em 2024 com a previsão baseada no histórico de cada município, entre os 319 municípios com pelo menos 100 mil habitantes no Censo 2022.

**311 municípios** superaram a previsão do Ridge e **202** registraram incidência acima do próprio máximo de 2010 a 2023. O excesso variou entre regiões e níveis de transmissão histórica. A magnitude desses contrastes dependeu da referência usada.

## Materiais

| Material | Arquivo |
| --- | --- |
| Delineamento, dados, métodos e resultados | [Relatório](documentacao/relatorio.md) |
| Proposta da disciplina | [Proposta v4](documentacao/Proposta_Projeto_v4.pdf) |
| Preparação dos dados e análise exploratória | [Notebook](analise_dengue.ipynb) e [figuras e tabelas](resultados/) |
| Validação retrospectiva (E3) | [Comparação dos modelos](analises/e3/validacao_temporal.csv) |
| Excesso em 2024 (E4) | [Tabela por município](analises/e4/tabela_2024.csv) |
| Hipóteses e sensibilidade (E5–E6) | [Efeitos e intervalos](analises/e5/resultados.csv) e [matriz hipótese × cenário](analises/e6/matriz.csv) |

## Reprodução

Use um clone com histórico completo. As análises E3–E6 consultam a extração congelada no commit `02449f9`. Execute os comandos a partir da raiz do repositório.

Para a análise exploratória e os testes do notebook:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests/
python -m jupyterlab analise_dengue.ipynb
```

No Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # se bloquear: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install -r requirements.txt
python -m jupyterlab analise_dengue.ipynb
```

A segunda célula do notebook imprime o Python e as versões das bibliotecas; se o caminho não for o da `.venv`, troque o kernel.

Para E3–E6, instale o `uv` e prepare o Python e as dependências fixadas. As etapas leem os insumos versionados e gravam as novas saídas em `reproducao/`.

```sh
UV_PYTHON_INSTALL_DIR="$PWD/analises/.uv-python" UV_CACHE_DIR="$PWD/analises/.uv-cache" \
  uv run --no-project --python 3.12.16 --with-requirements analises/e3/requirements.lock python --version

for etapa in e3 e4 e5 e6; do
  pasta="$PWD/analises/$etapa"
  bash "$pasta/rodar.sh" "$etapa.py" --saida "$pasta/reproducao" || break
done
```
