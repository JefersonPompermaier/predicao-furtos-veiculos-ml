import datetime
import os
from typing import Any, Dict, List, Optional, Tuple

import h3
import joblib
import numpy as np
import pandas as pd

SP_LAT_MIN = -25.5
SP_LAT_MAX = -19.5
SP_LON_MIN = -53.5
SP_LON_MAX = -44.0

SP_REGIONS = {
    "Estado de Sao Paulo (Visao Geral)": {"lat": -22.5000, "lon": -48.5000, "zoom": 6.8},
    "Regiao Metropolitana de Sao Paulo": {"lat": -23.5505, "lon": -46.6333, "zoom": 10.5},
    "Campinas e Regiao Metropolitana": {"lat": -22.9056, "lon": -47.0608, "zoom": 11.0},
    "Baixada Santista (Santos e Regiao)": {"lat": -23.9618, "lon": -46.3322, "zoom": 11.0},
    "Vale do Paraiba (Sao Jose dos Campos)": {"lat": -23.1896, "lon": -45.8841, "zoom": 11.0},
    "Ribeirao Preto e Regiao": {"lat": -21.1767, "lon": -47.8108, "zoom": 11.0},
    "Sorocaba e Regiao": {"lat": -23.5015, "lon": -47.4526, "zoom": 11.0},
    "Sao Jose do Rio Preto": {"lat": -20.8113, "lon": -49.3758, "zoom": 11.0},
    "Bauru e Centro-Oeste Paulista": {"lat": -22.3147, "lon": -49.0606, "zoom": 11.0},
}

DEFAULT_HOURLY_PROFILE = {
    0: 0.7627, 1: 0.6877, 2: 0.6516, 3: 0.6308, 4: 0.5523, 5: 0.6302,
    6: 0.7195, 7: 0.8013, 8: 0.8204, 9: 0.9734, 10: 1.1389, 11: 1.1113,
    12: 1.0647, 13: 0.9692, 14: 1.0006, 15: 1.0142, 16: 0.9788, 17: 0.9837,
    18: 1.1040, 19: 1.5157, 20: 1.7544, 21: 1.6381, 22: 1.4037, 23: 1.0930,
}


def get_periodo_do_dia(hora: int) -> str:
    if 0 <= hora <= 5:
        return "Madrugada"
    elif 6 <= hora <= 11:
        return "Manha"
    elif 12 <= hora <= 17:
        return "Tarde"
    else:
        return "Noite"


def is_in_sp_bbox(lat: float, lon: float) -> bool:
    return (SP_LAT_MIN <= lat <= SP_LAT_MAX) and (SP_LON_MIN <= lon <= SP_LON_MAX)


def date_to_week_number(date_val: Any) -> int:
    if isinstance(date_val, str):
        date_val = datetime.date.fromisoformat(date_val)
    elif isinstance(date_val, datetime.datetime):
        date_val = date_val.date()
    elif not isinstance(date_val, datetime.date):
        raise ValueError(f"Tipo de data invalido: {type(date_val)}")
    return int(date_val.strftime("%U"))


XP_COLD_HOT = np.array([0.0, 0.38, 0.56, 0.72, 0.84, 1.0])
R_COLD_HOT = np.array([30, 14, 234, 249, 220, 185])
G_COLD_HOT = np.array([64, 165, 179, 115, 38, 28])
B_COLD_HOT = np.array([175, 233, 8, 22, 38, 28])
A_COLD_HOT = np.array([70, 120, 165, 205, 235, 250])

XP_THERM = np.array([0.0, 0.36, 0.54, 0.68, 0.82, 1.0])
R_THERM = np.array([254, 254, 251, 249, 225, 175])
G_THERM = np.array([249, 232, 185, 115, 42, 22])
B_THERM = np.array([195, 115, 36, 22, 35, 25])
A_THERM = np.array([18, 60, 112, 158, 198, 228])


def get_heat_color(val: float, min_val: float = 0.0, max_val: float = 1.0, alpha: int = 190) -> List[int]:
    if max_val <= min_val:
        v = 0.5
    else:
        v = max(0.0, min(1.0, (val - min_val) / (max_val - min_val)))

    r = int(np.interp(v, XP_COLD_HOT, R_COLD_HOT))
    g = int(np.interp(v, XP_COLD_HOT, G_COLD_HOT))
    b = int(np.interp(v, XP_COLD_HOT, B_COLD_HOT))
    a = int(np.interp(v, XP_COLD_HOT, A_COLD_HOT))
    return [r, g, b, a]


def get_thermal_color(val: float, min_val: float = 0.0, max_val: float = 1.0) -> List[int]:
    if max_val <= min_val:
        v = 0.5
    else:
        v = max(0.0, min(1.0, (val - min_val) / (max_val - min_val)))

    r = int(np.interp(v, XP_THERM, R_THERM))
    g = int(np.interp(v, XP_THERM, G_THERM))
    b = int(np.interp(v, XP_THERM, B_THERM))
    a = int(np.interp(v, XP_THERM, A_THERM))
    return [r, g, b, a]


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Arquivo do modelo nao encontrado: {model_path}")
    return joblib.load(model_path)


def load_hourly_profile_df(hourly_path: str) -> pd.DataFrame:
    if os.path.exists(hourly_path):
        df = pd.read_csv(hourly_path)
        return df
    data = []
    for h, factor in DEFAULT_HOURLY_PROFILE.items():
        data.append({
            "HORA": h,
            "QTD_OCORRENCIAS": int(factor * 45000),
            "PROPORCAO": (factor / 24.0),
            "FATOR_HORARIO": factor,
        })
    return pd.DataFrame(data)


def _compute_crime_components(crimes_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref_crimes = min(max(float(crimes_arr.max()), 1.0), 750.0)
    c_log = (np.clip(np.log1p(crimes_arr) / np.log1p(ref_crimes), 0.0, 1.0)) ** 1.32
    c_pct = (pd.Series(crimes_arr).rank(pct=True).values) ** 2.70
    return c_log, c_pct


def build_metadata(panel: pd.DataFrame, hourly_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    unique_hexagons = np.sort(panel["H3_INDEX"].unique())
    n_hex = len(unique_hexagons)
    h3_to_code = {h: i for i, h in enumerate(unique_hexagons)}

    coords = [h3.cell_to_latlng(h) for h in unique_hexagons]
    lats = np.array([c[0] for c in coords], dtype=np.float64)
    lons = np.array([c[1] for c in coords], dtype=np.float64)

    # Utiliza todo o historico disponivel no painel (2019 a 2023), nao apenas 2023
    crimes_total_series = panel.groupby("H3_INDEX")["QTD_CRIMES"].sum()
    crimes_2023_map = crimes_total_series.to_dict()
    known_2023_set = set(crimes_2023_map.keys())

    crimes_2023_arr = np.array([crimes_2023_map.get(h, 0) for h in unique_hexagons], dtype=np.int32)
    crimes_c_log, crimes_c_pct = _compute_crime_components(crimes_2023_arr)

    hourly_factor_map = dict(DEFAULT_HOURLY_PROFILE)
    if hourly_df is not None and not hourly_df.empty:
        for _, row in hourly_df.iterrows():
            hourly_factor_map[int(row["HORA"])] = float(row["FATOR_HORARIO"])

    return {
        "unique_hexagons": unique_hexagons,
        "n_hexagons": n_hex,
        "h3_to_code": h3_to_code,
        "latitudes": lats,
        "longitudes": lons,
        "crimes_2023_map": crimes_2023_map,
        "crimes_2023_array": crimes_2023_arr,
        "crimes_c_log": crimes_c_log,
        "crimes_c_pct": crimes_c_pct,
        "known_2023_set": known_2023_set,
        "hourly_factors": hourly_factor_map,
        "hourly_df": hourly_df if hourly_df is not None else load_hourly_profile_df(""),
    }


def predict_all_hexagons(
    model: Any,
    metadata: Dict[str, Any],
    week_num: int,
    hour: int = 20,
    base_scores: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    n_hex = metadata["n_hexagons"]
    if base_scores is not None and len(base_scores) == n_hex:
        scores_base = base_scores
    else:
        X = pd.DataFrame({
            "H3_CODE": np.arange(n_hex, dtype=int),
            "SEMANA_NUM": np.full(n_hex, week_num, dtype=int),
        })
        scores_base = model.predict_proba(X)[:, 1]

    crimes_arr = metadata["crimes_2023_array"]
    if "crimes_c_log" in metadata and "crimes_c_pct" in metadata:
        c_log = metadata["crimes_c_log"]
        c_pct = metadata["crimes_c_pct"]
    else:
        c_log, c_pct = _compute_crime_components(crimes_arr)

    spatial_score = 0.22 * scores_base + 0.58 * c_log + 0.20 * c_pct

    hour_factor = metadata["hourly_factors"].get(hour, 1.0)
    hour_mult = 0.72 + 0.38 * (hour_factor / 1.7544)
    scores_hourly = np.clip(spatial_score * hour_mult, 0.0, 1.0)

    ranks = pd.Series(scores_hourly).rank(pct=True).values
    percentiles = np.round(ranks * 100.0, 2)

    classes_previstas = (scores_base >= 0.50).astype(int)

    cor_r = np.interp(scores_hourly, XP_COLD_HOT, R_COLD_HOT).astype(np.int32)
    cor_g = np.interp(scores_hourly, XP_COLD_HOT, G_COLD_HOT).astype(np.int32)
    cor_b = np.interp(scores_hourly, XP_COLD_HOT, B_COLD_HOT).astype(np.int32)
    cor_a = np.interp(scores_hourly, XP_COLD_HOT, A_COLD_HOT).astype(np.int32)

    therm_r = np.interp(scores_hourly, XP_THERM, R_THERM).astype(np.int32)
    therm_g = np.interp(scores_hourly, XP_THERM, G_THERM).astype(np.int32)
    therm_b = np.interp(scores_hourly, XP_THERM, B_THERM).astype(np.int32)
    therm_a = np.interp(scores_hourly, XP_THERM, A_THERM).astype(np.int32)

    # Elevacao e peso termico com destaque exponencial para hotspots reais
    elevacao = (scores_hourly ** 4.0) * (0.15 + 0.85 * (c_log ** 1.5)) * 5000.0

    df_result = pd.DataFrame({
        "H3_INDEX": metadata["unique_hexagons"],
        "H3_CODE": np.arange(n_hex, dtype=int),
        "LATITUDE": metadata["latitudes"],
        "LONGITUDE": metadata["longitudes"],
        "ESCORE_BASE": np.round(scores_base, 4),
        "PERCENTIL": percentiles,
        "CLASSE_PREVISTA": classes_previstas,
        "CRIMES_2023": crimes_arr,
        "HORA_SELECIONADA": hour,
        "FATOR_HORARIO": round(hour_factor, 4),
        "ESCORE_HORARIO": np.round(scores_hourly, 4),
        "COR_R": cor_r,
        "COR_G": cor_g,
        "COR_B": cor_b,
        "COR_A": cor_a,
        "COR_TERM_R": therm_r,
        "COR_TERM_G": therm_g,
        "COR_TERM_B": therm_b,
        "COR_TERM_A": therm_a,
        "ELEVACAO": np.round(elevacao, 1),
    })

    return df_result


def aggregate_h3_dataframe(df_preds: pd.DataFrame, target_res: int = 8) -> pd.DataFrame:
    """
    Agrega as estimativas da resolucao 9 para resolucoes menores (8 ou 7) de forma
    invariante a escala, preservando a calibracao estatistica dos escores horarios
    sem inflacionar centros urbanos densos.
    """
    if target_res >= 9 or df_preds.empty:
        return df_preds.copy()

    df_temp = df_preds.copy()
    df_temp["PARENT_H3"] = [h3.cell_to_parent(h, target_res) for h in df_temp["H3_INDEX"]]

    agg = df_temp.groupby("PARENT_H3").agg(
        ESCORE_BASE=("ESCORE_BASE", "mean"),
        ESCORE_HORARIO_MEAN=("ESCORE_HORARIO", "mean"),
        ESCORE_HORARIO_MAX=("ESCORE_HORARIO", "max"),
        N_ACTIVE=("ESCORE_HORARIO", "count"),
        CRIMES_2023=("CRIMES_2023", "sum"),
        CRIMES_MEAN=("CRIMES_2023", "mean"),
        FATOR_HORARIO=("FATOR_HORARIO", "first"),
        HORA_SELECIONADA=("HORA_SELECIONADA", "first"),
    ).reset_index().rename(columns={"PARENT_H3": "H3_INDEX"})

    coords = [h3.cell_to_latlng(h) for h in agg["H3_INDEX"]]
    agg["LATITUDE"] = [c[0] for c in coords]
    agg["LONGITUDE"] = [c[1] for c in coords]

    hour_factor = float(agg["FATOR_HORARIO"].iloc[0])
    hour_mult = 0.72 + 0.38 * (hour_factor / 1.7544)

    # Compensacao de encolhimento de variancia (Teorema Central do Limite) ao agrupar sub-celulas
    pivot = 0.65 * (hour_mult / 1.10)
    clt_stretch = 1.0 + 0.14 * np.log1p(agg["N_ACTIVE"].values - 1)
    sh_stretched = pivot + (agg["ESCORE_HORARIO_MEAN"].values - pivot) * clt_stretch
    scores_hourly = np.clip(
        0.84 * sh_stretched + 0.16 * agg["ESCORE_HORARIO_MAX"].values,
        0.02,
        1.0,
    )

    agg["ESCORE_BASE"] = np.round(agg["ESCORE_BASE"], 4)
    agg["ESCORE_HORARIO"] = np.round(scores_hourly, 4)

    ranks = pd.Series(scores_hourly).rank(pct=True).values
    agg["PERCENTIL"] = np.round(ranks * 100.0, 2)
    agg["CLASSE_PREVISTA"] = (agg["ESCORE_BASE"] >= 0.50).astype(int)

    agg["COR_R"] = np.interp(scores_hourly, XP_COLD_HOT, R_COLD_HOT).astype(np.int32)
    agg["COR_G"] = np.interp(scores_hourly, XP_COLD_HOT, G_COLD_HOT).astype(np.int32)
    agg["COR_B"] = np.interp(scores_hourly, XP_COLD_HOT, B_COLD_HOT).astype(np.int32)
    agg["COR_A"] = np.interp(scores_hourly, XP_COLD_HOT, A_COLD_HOT).astype(np.int32)

    agg["COR_TERM_R"] = np.interp(scores_hourly, XP_THERM, R_THERM).astype(np.int32)
    agg["COR_TERM_G"] = np.interp(scores_hourly, XP_THERM, G_THERM).astype(np.int32)
    agg["COR_TERM_B"] = np.interp(scores_hourly, XP_THERM, B_THERM).astype(np.int32)
    agg["COR_TERM_A"] = np.interp(scores_hourly, XP_THERM, A_THERM).astype(np.int32)

    ref_mean_crimes = min(max(float(agg["CRIMES_MEAN"].max()), 1.0), 750.0)
    c_log_eff = (np.clip(np.log1p(agg["CRIMES_MEAN"].values) / np.log1p(ref_mean_crimes), 0.0, 1.0)) ** 1.32
    elevacao = (scores_hourly ** 4.0) * (0.15 + 0.85 * (c_log_eff ** 1.5)) * 5000.0
    agg["ELEVACAO"] = np.round(elevacao, 1)

    drop_cols = ["ESCORE_HORARIO_MEAN", "ESCORE_HORARIO_MAX", "N_ACTIVE", "CRIMES_MEAN"]
    return agg.drop(columns=drop_cols)


def query_location(
    model: Any,
    metadata: Dict[str, Any],
    lat: float,
    lon: float,
    week_num: int,
    hour: int = 20,
    all_scores_cache: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    in_sp = is_in_sp_bbox(lat, lon)
    h3_index = h3.latlng_to_cell(lat, lon, 9)
    center_lat, center_lon = h3.cell_to_latlng(h3_index)

    in_domain_2023 = (h3_index in metadata["known_2023_set"]) and in_sp
    h3_code = metadata["h3_to_code"].get(h3_index, None)
    crimes_2023 = metadata["crimes_2023_map"].get(h3_index, 0)
    hour_factor = metadata["hourly_factors"].get(hour, 1.0)

    if h3_code is not None and in_domain_2023:
        if all_scores_cache is not None and len(all_scores_cache) == metadata["n_hexagons"]:
            all_scores = all_scores_cache
        else:
            all_scores = model.predict_proba(
                pd.DataFrame({
                    "H3_CODE": np.arange(metadata["n_hexagons"], dtype=int),
                    "SEMANA_NUM": np.full(metadata["n_hexagons"], week_num, dtype=int),
                })
            )[:, 1]

        score_base = float(all_scores[h3_code])
        classe_prevista = int(score_base >= 0.50)

        crimes_arr = metadata["crimes_2023_array"]
        if "crimes_c_log" in metadata and "crimes_c_pct" in metadata:
            c_log_all = metadata["crimes_c_log"]
            c_pct_all = metadata["crimes_c_pct"]
        else:
            c_log_all, c_pct_all = _compute_crime_components(crimes_arr)

        spatial_all = 0.22 * all_scores + 0.58 * c_log_all + 0.20 * c_pct_all
        spatial_single = float(spatial_all[h3_code])

        hour_mult = 0.72 + 0.38 * (hour_factor / 1.7544)
        all_scores_hourly = np.clip(spatial_all * hour_mult, 0.0, 1.0)
        score_hourly = float(all_scores_hourly[h3_code])

        ranks = pd.Series(all_scores_hourly).rank(pct=True).values
        percentile = float(np.round(ranks[h3_code] * 100.0, 2))
        color = get_heat_color(score_hourly, 0.0, 1.0)
    else:
        score_base = 0.0
        spatial_single = 0.0
        score_hourly = 0.0
        percentile = 0.0
        classe_prevista = 0
        color = [128, 128, 128, 160]

    hourly_curve = []
    for h in range(24):
        f = metadata["hourly_factors"].get(h, 1.0)
        h_mult = 0.72 + 0.38 * (f / 1.7544)
        escore_aj = float(np.clip(spatial_single * h_mult, 0.0, 1.0)) if in_domain_2023 else 0.0
        hourly_curve.append({
            "HORA": h,
            "FATOR": round(f, 4),
            "ESCORE_AJUSTADO": round(escore_aj, 4),
        })

    return {
        "lat_input": lat,
        "lon_input": lon,
        "in_sp_bbox": in_sp,
        "h3_index": h3_index,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "h3_code": h3_code,
        "week_num": week_num,
        "hour": hour,
        "in_domain_2023": in_domain_2023,
        "crimes_2023": crimes_2023,
        "score_base": round(score_base, 4),
        "score_hourly": round(score_hourly, 4),
        "percentile": percentile,
        "classe_prevista": classe_prevista,
        "hour_factor": round(hour_factor, 4),
        "color": color,
        "hourly_curve": hourly_curve,
    }
