# Previsão e mapeamento de furtos e roubos de veículos

Projeto da disciplina de Planejamento e Gestão de Projetos da Universidade Federal da Fronteira Sul (UFFS). Reúne o processamento de registros da SSP-SP de 2019 a 2023, um classificador Random Forest e uma aplicação Streamlit com mapas H3 e consulta por coordenadas.

## Autores

- Jeferson Solforoso Pompermaier
- Alexsandro Lazzaretti
- Murilo Gemi De Carli

## Arquivos do trabalho

- Artigo: [PDF](article/Predição_de_furtos_e_roubos_de_veículos.pdf), [LaTeX](article/artigo.tex) e [figuras](article/figuras/).
- [Business Model Canvas](docs/business_model_canvas.pdf).
- Notebooks: [exploração dos dados](notebooks/01_exploracao_dados.ipynb), [pré-processamento](notebooks/02_pre_processamento.ipynb), [modelagem](notebooks/03_modelagem_baseline.ipynb) e [reprodução dos resultados](notebooks/04_reproducao.ipynb).
- Aplicação: [código](app/main.py) e [Streamlit](https://predicao-furtos-veiculos.streamlit.app/).
- [Modelo treinado](models/baseline.joblib), [dados processados](data/SP/processed/) e [métricas](docs/metricas_sprint4.json).

## Executar a aplicação

Na raiz do repositório, com Python 3.12:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-reproducao.txt
.venv/Scripts/python.exe -m streamlit run app/main.py
```

## Reproduzir os resultados

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe scripts/verificar_resultados.py
```

O verificador carrega o modelo e os dados processados e grava as métricas em `docs/metricas_sprint4.json`. O treinamento usa `src/train_pipeline.py` e os arquivos brutos da SSP-SP em `data/SP/raw/`; sua execução sobrescreve o modelo e os CSVs processados. A descrição da fonte está em [data/README.md](data/README.md).

## Compilar o artigo

Com LaTeX instalado, execute dentro de `article/`:

```sh
pdflatex -interaction=nonstopmode -halt-on-error artigo.tex
pdflatex -interaction=nonstopmode -halt-on-error artigo.tex
```

O projeto LaTeX utiliza `artigo.tex`, `sbc-template.sty` e a pasta `figuras/`.
