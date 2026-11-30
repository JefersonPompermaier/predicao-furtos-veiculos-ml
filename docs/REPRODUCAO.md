# Reprodução da entrega final

Execute os comandos a partir da raiz do repositório, exceto onde indicado.
Ambiente de referência: Python 3.12, com versões registradas em
`requirements-reproducao.txt`. Esse arquivo congela o ambiente local usado na
verificação; `requirements.txt` continua sendo a lista da aplicação em nuvem.

## 1. Preparar o ambiente

```powershell
git clone https://github.com/JefersonPompermaier/predicao-furtos-veiculos-ml.git
cd predicao-furtos-veiculos-ml
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements-reproducao.txt
```

Em Linux/macOS e no Colab, substitua `.venv/Scripts/python.exe` por
`.venv/bin/python` ou pelo interpretador do notebook. A instalação em ambiente
limpo depende da disponibilidade dessas versões no índice de pacotes; o arquivo
de versões não é uma imagem de contêiner nem garante execução idêntica em toda plataforma.

## 2. Executar com os artefatos versionados

Verifique a presença de:

- `models/baseline.joblib`;
- `data/SP/processed/painel_h3_semanal.csv`;
- `data/SP/processed/perfil_horario.csv`.

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe article/verificar_resultados.py
.venv/Scripts/python.exe -m streamlit run app/main.py
```

O segundo comando reconstrói o teste temporal a partir dos dados processados,
carrega o modelo salvo e atualiza `article/metricas_sprint4.json`; não treina
nem substitui o modelo. A grade conceitual tem 14.832.050 combinações célula/semana;
reserve memória e tempo para a avaliação. Compare os hashes e as métricas com a
versão entregue. Esperado: ROC-AUC 0,7357533, precisão positiva 0,0724337 e
revocação positiva 0,6942981. As 25 verificações automatizadas não substituem
o ensaio visual e a avaliação com usuários.

## 3. Notebook final e Google Colab

Abra `notebooks/04_entrega_final.ipynb`. Ele configura o diretório do projeto,
verifica os artefatos, executa testes e recalcula os números do artigo. No Colab,
a célula inicial clona o repositório se ele ainda não estiver disponível.
Para usar as alterações desta entrega no Colab, elas precisam estar publicadas
no repositório ou o checkout completo precisa ser enviado ao ambiente.

Os notebooks 01–03 preservam o histórico de experimentação. Seus resultados
armazenados podem diferir da avaliação final; a referência de entrega é o
verificador do artigo. O notebook 04 foi preparado para execução local e Colab;
a execução no serviço Colab deve ser confirmada pela equipe.

## 4. Reconstruir os dados e treinar novamente

Os dados brutos não estão neste checkout e são ignorados pelo Git. Obtenha os
microdados de furto e roubo de veículos de 2019–2023 no portal da SSP-SP,
conforme `data/README.md`, e coloque-os em `data/SP/raw/`, seguindo o padrão
`FURTO_VEICULO_AAAA_MM.xls` e `ROUBO_VEICULO_AAAA_MM.xls`.
O pipeline lê esses arquivos como texto tabulado UTF-16LE, apesar da extensão.

O coletor `src/scraper_ssp_sp.py` usa `requests` e `beautifulsoup4`; sua execução
depende da estrutura e disponibilidade do portal externo. Instale
`beautifulsoup4` separadamente se optar pelo coletor. A coleta não foi repetida
na revisão final. Os 119 arquivos históricos não comprovam completude das 120
combinações possíveis (5 anos × 12 meses × 2 naturezas); audite a cobertura
antes de interpretar os totais ou alegar reprodução exata do treinamento.

Após conferir os dados e guardar cópia dos artefatos entregues:

```powershell
.venv/Scripts/python.exe src/train_pipeline.py
.venv/Scripts/python.exe article/verificar_resultados.py
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

**O treinamento sobrescreve os dois CSVs processados e o modelo.** O classificador
usa 50 árvores, profundidade máxima 5, `random_state=42` e classes balanceadas.
Diferenças na fonte ou nas dependências podem alterar os resultados. O novo
treinamento não foi executado nesta revisão, pois os brutos estão ausentes.

## 5. Compilar o artigo

Com LaTeX e os pacotes indicados no preâmbulo instalados:

```powershell
cd article
pdflatex -interaction=nonstopmode -halt-on-error artigo.tex
pdflatex -interaction=nonstopmode -halt-on-error artigo.tex
```

O arquivo `artigo.pdf` deve ser conferido antes de substituir o PDF de entrega
`Predição_de_furtos_e_roubos_de_veículos.pdf`. No Overleaf, envie `artigo.tex` e
`sbc-template.sty` e escolha `artigo.tex` como documento principal.

## 6. Ensaio de aceite

Abra a aplicação e confira mapa, troca entre resoluções H3 7/8/9, horário e
turno, consulta de coordenadas e download CSV. Confirme mensagens para locais
sem histórico e fora da área atendida. O roteiro detalhado está em
`docs/sprint5/ROTEIRO.md`. O mapa é um índice exploratório; seu escore não é
uma probabilidade calibrada. A avaliação estatística pertence ao Random Forest.
