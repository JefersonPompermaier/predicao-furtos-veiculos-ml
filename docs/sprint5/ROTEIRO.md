# Apresentação final — roteiro de 8 minutos

A duração é uma sugestão de ensaio; ajuste ao tempo definido pelo professor.
Distribuição sugerida entre os três autores, a confirmar pela equipe:
uma pessoa apresenta problema e dados, outra explica modelo e resultados,
outra demonstra o produto e encerra. Não representa registro de participação.

| Slide | Tempo | Fala e ação |
|---|---|---|
| 1. Projeto | 30 s | Apresentar autores, disciplina e objetivo do MVP. |
| 2. Problema e objetivo | 45 s | Explicar a necessidade de organizar os registros e explorar concentração espacial. Evitar promessa de redução de crimes. |
| 3. Dados e pipeline | 60 s | Descrever SSP-SP 2019–2023, 1.059.218 registros georreferenciados e 55.970 células. Explicar coleta, limpeza, H3, modelo e interface. |
| 4. Modelo e avaliação | 60 s | Explicar duas variáveis, treino até 2022 e teste em 2023. O domínio espacial retrospectivo é uma limitação. |
| 5. Resultados | 60 s | Apresentar AUC, revocação e precisão. AUC não é acurácia; a baixa precisão gera muitos falsos alertas. |
| 6. Demonstração | 120 s | Executar a sequência abaixo. Se a nuvem falhar, usar a aplicação local preparada antes da fala. |
| 7. Limitações e próximos passos | 60 s | Distinguir classificador e mapa, descrever validação temporal, qualidade de dados e avaliação com usuários. |
| 8. Entrega e conclusão | 45 s | Mostrar artigo, notebook e reprodução. Encerrar com a integração técnica alcançada e os limites de validade. |

## Demonstração e aceite

Antes do ensaio, iniciar `python -m streamlit run app/main.py`, aguardar o
carregamento do modelo e testar a conectividade do mapa base.

1. Abrir o mapa e apresentar sua escala azul–vermelho.
2. Escolher uma região disponível e mostrar a mesma área em H3 9 e H3 7.
3. Alterar horário e turno, explicando que o perfil horário é global.
4. Consultar latitude -23.5505 e longitude -46.6333. Descrever o resultado
   efetivamente exibido, inclusive se não houver histórico na célula.
5. Consultar uma coordenada fora de São Paulo e conferir a mensagem.
6. Baixar o CSV e conferir que há escores e identificadores H3.
7. Explicar: escore 0,8 não significa chance de crime de 80%; ausência de
   histórico não é evidência de segurança.

Registrar em `ENTREGA.md` a data, responsáveis e resultado do ensaio.
Somente marcar a review como concluída depois da apresentação real.

## Perguntas prováveis

**Por que Random Forest?** Baseline para relações não lineares, integrado ao
ecossistema Python. Não foi demonstrada superioridade sobre outros modelos.

**73,58% é a taxa de acerto?** Não. É a ROC-AUC; a acurácia é cerca de 66,51%.
Em base desbalanceada, interpretar também precisão e revocação.

**Serve para prever crimes hoje?** Os dados terminam em 2023. A validade em
períodos posteriores e o impacto operacional ainda precisam de avaliação.

**O que o projeto demonstrou?** Integração entre dados, classificação e
visualização, com métricas reproduzíveis a partir dos artefatos processados.
