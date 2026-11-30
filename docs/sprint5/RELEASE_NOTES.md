# Sprint 5 — Entrega final

Versão sugerida: `v1.0.0`. Estado: candidata local; publicação no GitHub pendente.

## Entrega consolidada

- Pipeline SSP-SP 2019–2023, grade H3 e Random Forest com teste temporal de 2023.
- Aplicação Streamlit com mapa multirresolução, modulação horária, consulta por local e CSV.
- Artigo completo com Trabalhos Futuros e Conclusão, preservando as métricas auditadas.
- Guia de reprodução, ambiente congelado, notebook final e roteiro de apresentação.
- Apresentação editável em `docs/sprint5/apresentacao_final.pptx`.

## Resultados de referência

ROC-AUC: 0,7358; revocação positiva: 0,6943; precisão positiva: 0,0724.
Fonte: `article/metricas_sprint4.json`. São métricas do classificador;
não validam o escore heurístico do mapa nem demonstram redução de crimes.

## Limitações conhecidas

Dados encerrados em 2023; ausência de validação operacional com usuários;
baixa precisão positiva; universo espacial definido retrospectivamente;
perfil horário global e contagens históricas usados no mapa sem teste prospectivo.
O treinamento integral depende de dados brutos externos, ausentes do checkout.

## Publicação

Após revisar os arquivos e registrar o commit final, criar uma tag `v1.0.0`
nesse commit e uma release no GitHub com este texto, o artigo PDF e os slides.
Não apontar a release para o commit antigo da Sprint 4. Registrar o endereço
e o commit em `ENTREGA.md`. A publicação não é comprovada por este documento.
