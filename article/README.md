# Artigo — Sprint 4

O arquivo `artigo.tex` contém o artigo incremental até a Sprint 4, incluindo
Resultados, Discussão e Limitações. O PDF correspondente é
`Predição_de_furtos_e_roubos_de_veículos.pdf`.

## Compilar

Em uma instalação LaTeX com os pacotes usados pelo artigo, execute dentro de
`article/`:

```sh
pdflatex -interaction=nonstopmode -halt-on-error artigo.tex
pdflatex -interaction=nonstopmode -halt-on-error artigo.tex
```

São necessárias duas passagens para resolver referências a tabelas e citações.
O arquivo produzido é `artigo.pdf`; o PDF de entrega usa o nome já adotado
pelo repositório. No Overleaf, use `artigo.tex` como documento principal e
inclua `sbc-template.sty` no projeto.

O estilo SBC foi obtido sem alterações no
[diretório de modelos do SBGames](https://www.sbgames.org/arquivos/Template_SBC/template-latex/sbc-template.sty).
Ele foi incluído porque o artigo já dependia desse arquivo, que não estava
versionado no repositório.

## Reproduzir os números

Na raiz do repositório, em um ambiente com `requirements.txt` instalado:

```sh
python article/verificar_resultados.py
python -m unittest discover -s tests -v
```

O primeiro comando carrega o modelo existente, reconstrói o teste temporal de
2023 e grava `article/metricas_sprint4.json`. Não treina nem sobrescreve o
modelo. Também calcula a saída cartográfica da semana 42 às 20h nas resoluções
H3 9, 8 e 7. A avaliação usa `n_jobs=1` para manter a ordem de soma das árvores
e evitar pequenas variações numéricas no desempate de escores, sem alterar o
artefato salvo. O segundo comando executa os 25 testes existentes.

Os números do artigo são os recalculados dos artefatos versionados; os suportes
de classe da saída armazenada no notebook de modelagem diferem desses valores.
As métricas preditivas avaliam apenas o Random Forest. As contagens de células
críticas descrevem a saída heurística do mapa, sem validar sua capacidade de
prever ocorrências futuras.
