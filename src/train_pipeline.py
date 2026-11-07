"""
Pipeline completo de pre-processamento geoespacial e treinamento do modelo
baseline de predicao de furtos e roubos de veiculos (SSP-SP) utilizando
todos os dados historicos disponiveis (2019 a 2023 - 119 arquivos brutos).
"""

import csv
import glob
import os
import time

import h3
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "SP", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "SP", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
H3_RES = 9


def load_all_raw_files(raw_dir: str = RAW_DIR) -> pd.DataFrame:
    all_files = sorted(glob.glob(os.path.join(raw_dir, "*_VEICULO_*.xls")))
    print(f"Total de arquivos brutos encontrados: {len(all_files)}")

    cols_needed = {"LATITUDE", "LONGITUDE", "DATAOCORRENCIA", "HORAOCORRENCIA"}
    dfs = []
    for f in all_files:
        try:
            df_temp = pd.read_csv(
                f,
                sep="\t",
                encoding="utf-16le",
                dtype=str,
                usecols=lambda c: c in cols_needed,
                on_bad_lines="skip",
            )
        except Exception:
            df_temp = pd.read_csv(
                f,
                sep="\t",
                encoding="utf-16le",
                dtype=str,
                usecols=lambda c: c in cols_needed,
                quoting=csv.QUOTE_NONE,
                on_bad_lines="skip",
            )
        dfs.append(df_temp)

    df = pd.concat(dfs, ignore_index=True)
    print(f"Total de registros brutos carregados: {len(df):,}")
    return df


def build_hourly_profile(df: pd.DataFrame, out_path: str) -> pd.DataFrame:
    horas = pd.to_numeric(df["HORAOCORRENCIA"].astype(str).str.split(":").str[0], errors="coerce")
    horas_valid = horas[(horas >= 0) & (horas <= 23)].dropna().astype(int)
    h_counts = horas_valid.value_counts().reindex(range(24), fill_value=0)
    h_prop = h_counts / h_counts.sum()
    h_factor = h_prop * 24.0

    df_hourly = pd.DataFrame({
        "HORA": range(24),
        "QTD_OCORRENCIAS": h_counts.values,
        "PROPORCAO": np.round(h_prop.values, 6),
        "FATOR_HORARIO": np.round(h_factor.values, 4),
    })
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_hourly.to_csv(out_path, index=False)
    print(f"Perfil horario salvo em {out_path} ({int(h_counts.sum()):,} registros com horario valido)")
    return df_hourly


def build_h3_weekly_panel(df: pd.DataFrame, out_path: str) -> pd.DataFrame:
    df_geo = df.dropna(subset=["LATITUDE", "LONGITUDE"]).copy()
    df_geo["LATITUDE"] = pd.to_numeric(df_geo["LATITUDE"].str.replace(",", "."), errors="coerce")
    df_geo["LONGITUDE"] = pd.to_numeric(df_geo["LONGITUDE"].str.replace(",", "."), errors="coerce")

    df_geo = df_geo.dropna(subset=["LATITUDE", "LONGITUDE"])
    df_geo = df_geo[(df_geo["LATITUDE"] != 0) & (df_geo["LONGITUDE"] != 0)]
    df_geo = df_geo[(df_geo["LATITUDE"] < -19) & (df_geo["LATITUDE"] > -26)]
    df_geo = df_geo[(df_geo["LONGITUDE"] < -44) & (df_geo["LONGITUDE"] > -54)]

    df_geo["DATAOCORRENCIA"] = pd.to_datetime(df_geo["DATAOCORRENCIA"], errors="coerce", dayfirst=True)
    df_geo = df_geo.dropna(subset=["DATAOCORRENCIA"])
    df_geo = df_geo[(df_geo["DATAOCORRENCIA"].dt.year >= 2019) & (df_geo["DATAOCORRENCIA"].dt.year <= 2023)]
    df_geo["ANO_SEMANA"] = df_geo["DATAOCORRENCIA"].dt.strftime("%Y-%U")

    print(f"Total de registros georreferenciados validos (2019-2023): {len(df_geo):,}")

    lats = df_geo["LATITUDE"].values
    lons = df_geo["LONGITUDE"].values
    df_geo["H3_INDEX"] = [h3.latlng_to_cell(lat, lon, H3_RES) for lat, lon in zip(lats, lons)]

    df_agg = df_geo.groupby(["H3_INDEX", "ANO_SEMANA"]).size().reset_index(name="QTD_CRIMES")
    df_agg["ALVO"] = (df_agg["QTD_CRIMES"] > 0).astype(int)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_agg.to_csv(out_path, index=False)
    print(
        f"Painel H3 semanal salvo em {out_path}: {df_agg.shape[0]:,} linhas | "
        f"{df_agg['H3_INDEX'].nunique():,} hexagonos unicos | "
        f"{df_agg['ANO_SEMANA'].nunique()} semanas"
    )
    return df_agg


def train_and_save_baseline(df_agg: pd.DataFrame, model_path: str):
    unique_hex = np.sort(df_agg["H3_INDEX"].unique())
    unique_weeks = np.sort(df_agg["ANO_SEMANA"].unique())
    n_hex = len(unique_hex)
    n_weeks = len(unique_weeks)
    total_grid = n_hex * n_weeks
    print(f"Construindo grade espaco-temporal completa: {n_hex:,} x {n_weeks} = {total_grid:,} observacoes...")

    hex_to_code = pd.Series(np.arange(n_hex, dtype=np.int32), index=unique_hex)
    week_to_idx = pd.Series(np.arange(n_weeks, dtype=np.int32), index=unique_weeks)
    week_nums = np.array([int(str(w).split("-")[1]) for w in unique_weeks], dtype=np.int32)

    h3_code_col = np.tile(np.arange(n_hex, dtype=np.int32), n_weeks)
    semana_num_col = np.repeat(week_nums, n_hex)
    alvo_col = np.zeros(total_grid, dtype=np.int8)

    pos_h = df_agg["H3_INDEX"].map(hex_to_code).values
    pos_w = df_agg["ANO_SEMANA"].map(week_to_idx).values
    flat_idx = pos_w * n_hex + pos_h
    alvo_col[flat_idx] = 1

    split_point = int(total_grid * 0.8)
    X_train = pd.DataFrame({
        "H3_CODE": h3_code_col[:split_point],
        "SEMANA_NUM": semana_num_col[:split_point],
    })
    y_train = alvo_col[:split_point]

    X_test = pd.DataFrame({
        "H3_CODE": h3_code_col[split_point:],
        "SEMANA_NUM": semana_num_col[split_point:],
    })
    y_test = alvo_col[split_point:]

    print(f"Treino (80%): {len(X_train):,} | Teste (20%): {len(X_test):,}")

    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=5,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    acc = accuracy_score(y_test, y_pred)

    print(f"ROC-AUC no conjunto de teste temporal: {auc:.4f} | Acuracia: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Modelo salvo em {model_path} ({size_mb:.2f} MB)")
    return model


def main():
    t0 = time.time()
    df_raw = load_all_raw_files(RAW_DIR)
    build_hourly_profile(df_raw, os.path.join(PROCESSED_DIR, "perfil_horario.csv"))
    df_agg = build_h3_weekly_panel(df_raw, os.path.join(PROCESSED_DIR, "painel_h3_semanal.csv"))
    train_and_save_baseline(df_agg, os.path.join(MODELS_DIR, "baseline.joblib"))
    print(f"Pipeline concluido em {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
