"""Recalcula os resultados do artigo usando os artefatos exportados, sem treinar.

Executar na raiz do repositório: python article/verificar_resultados.py
"""

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, classification_report, confusion_matrix, roc_auc_score

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.model_service import aggregate_h3_dataframe, build_metadata, predict_all_hexagons

panel = pd.read_csv(root / 'data/SP/processed/painel_h3_semanal.csv')
hourly = pd.read_csv(root / 'data/SP/processed/perfil_horario.csv')
model = joblib.load(root / 'models/baseline.joblib')
# Ordem fixa de soma das árvores evita desempates por arredondamento em paralelo.
# A configuração vale somente para esta avaliação; o arquivo não é alterado.
model.set_params(n_jobs=1)
hexes = np.sort(panel.H3_INDEX.unique())
weeks = np.sort(panel.ANO_SEMANA.unique())
nh, nw = len(hexes), len(weeks)
split_week = int(nw * 0.8)
# O corte por semana reproduz exatamente o corte de linhas do treinamento atual.
assert split_week * nh == int(nh * nw * 0.8)
test_weeks = weeks[split_week:]
targets = np.zeros((len(test_weeks), nh), dtype=np.int8)
test_panel = panel[panel.ANO_SEMANA.isin(test_weeks)]
wi = pd.Index(test_weeks).get_indexer(test_panel.ANO_SEMANA)
hi = pd.Index(hexes).get_indexer(test_panel.H3_INDEX)
targets[wi, hi] = 1
scores = []
for week in test_weeks:
    X = pd.DataFrame({'H3_CODE': np.arange(nh, dtype=np.int32), 'SEMANA_NUM': np.full(nh, int(week.split('-')[1]), dtype=np.int32)})
    scores.append(model.predict_proba(X)[:, 1])
y = targets.ravel()
p = np.concatenate(scores)
metadata = build_metadata(panel, hourly)
df = predict_all_hexagons(model, metadata, week_num=42, hour=20)
resolutions = {}
for res in (9, 8, 7):
    agg = df if res == 9 else aggregate_h3_dataframe(df, target_res=res)
    resolutions[res] = {'cells': len(agg), 'critical_cells': int((agg.ESCORE_HORARIO >= .8).sum()), 'critical_share': float((agg.ESCORE_HORARIO >= .8).mean())}
result = {
    'artifact_source_commit': '4e81b6e39e804146ebe2a364720c0546e84c450a',
    'artifact_sha256': {
        str(path): hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in ('models/baseline.joblib', 'data/SP/processed/painel_h3_semanal.csv', 'data/SP/processed/perfil_horario.csv')
    },
    'positive_panel_rows': len(panel), 'georeferenced_records': int(panel.QTD_CRIMES.sum()),
    'h3_cells': nh, 'weeks': nw, 'full_grid': nh*nw,
    'train_samples': split_week*nh, 'test_samples': len(y),
    'train_weeks': [weeks[0], weeks[split_week-1]], 'test_weeks': [test_weeks[0], test_weeks[-1]],
    'hourly_records': int(hourly.QTD_OCORRENCIAS.sum()),
    'roc_auc': float(roc_auc_score(y,p)), 'average_precision': float(average_precision_score(y,p)),
    'accuracy': float(accuracy_score(y,p>=.5)), 'positive_prevalence': float(y.mean()),
    'confusion_matrix': confusion_matrix(y,p>=.5).tolist(),
    'classification_report': classification_report(y,p>=.5,output_dict=True),
    'model_bytes': (root/'models/baseline.joblib').stat().st_size,
    'resolution_scenario': {'week':42, 'hour':20, 'results':resolutions},
    'model_params': {k:model.get_params()[k] for k in ['n_estimators','max_depth','random_state','class_weight']},
    'evaluation_n_jobs': 1,
}
out = root / 'article/metricas_sprint4.json'
out.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=int),encoding='utf-8')
print(out.read_text(encoding='utf-8'))

