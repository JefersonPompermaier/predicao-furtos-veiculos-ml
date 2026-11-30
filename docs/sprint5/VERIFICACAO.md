# Verificação local da entrega

Data: 30/11/2026. Ambiente: Windows, Python 3.12.10;
versões de pacotes em `requirements-reproducao.txt`.

| Verificação executada | Resultado |
|---|---|
| `python -m unittest discover -s tests -v` | 25 testes aprovados |
| `python article/verificar_resultados.py` | Métricas e hashes reproduzidos sem alteração do modelo |
| Células de código do notebook 04, em ordem, no interpretador local | Todas executadas; hashes e métricas conferidos |
| `AppTest.from_file('app/main.py').run(timeout=45)` | Zero exceções e zero mensagens de erro; três abas carregadas |
| Artigo compilado com duas passagens de `pdflatex` | PDF de 15 páginas; sem referências indefinidas ou caixas excedentes reportadas |
| PDF renderizado e conferido | Paginação, tabelas e seções finais verificadas |
| Apresentação editável | Oito slides renderizados e conferidos; validação de estrutura, geometria, fontes e reimportação aprovada |
| `git diff --check` | Sem erros de whitespace |

Métricas reproduzidas: ROC-AUC 0,7357533104; precisão positiva 0,0724337293;
revocação positiva 0,6942981197. Os hashes de modelo, painel e perfil horário
permanecem registrados em `article/metricas_sprint4.json`.

O AppTest valida a execução no ambiente de teste do Streamlit; não comprova o
desenho do mapa no navegador, o funcionamento da nuvem nem a usabilidade em campo.
O Streamlit emitiu avisos de depreciação de `use_container_width` e de configuração
de CORS. A aplicação permaneceu executável; esses avisos não foram tratados como
evidência de falha ou de aprovação de segurança.

Não foram executados: instalação em ambiente limpo, coleta externa, treinamento
integral sem os brutos, execução no Colab, abertura no PowerPoint nativo e ensaio
com a equipe. Publicação no GitHub, sincronização do Overleaf e encerramento do
Kanban não fazem parte das evidências locais acima.
