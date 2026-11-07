import datetime
import os
import sys
from typing import Optional

import h3
import joblib
import numpy as np
import pandas as pd
try:
    import pydeck as pdk
    import streamlit as st
except ImportError:
    pdk = None
    st = None

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model_service import (
    DEFAULT_HOURLY_PROFILE,
    SP_REGIONS,
    aggregate_h3_dataframe,
    build_metadata,
    date_to_week_number,
    get_heat_color,
    get_periodo_do_dia,
    get_thermal_color,
    is_in_sp_bbox,
    load_hourly_profile_df,
    load_model,
    predict_all_hexagons,
    query_location,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "baseline.joblib")
PANEL_PATH = os.path.join(BASE_DIR, "data", "SP", "processed", "painel_h3_semanal.csv")
HOURLY_PATH = os.path.join(BASE_DIR, "data", "SP", "processed", "perfil_horario.csv")

if st is not None:
    st.set_page_config(
        page_title="Predicao de Risco Criminal Veicular - SSP/SP",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def cache_resource_decorator(fn):
    if st is not None:
        return st.cache_resource(fn)
    return fn


def cache_data_decorator(fn):
    if st is not None:
        return st.cache_data(fn)
    return fn


@cache_resource_decorator
def get_model():
    return load_model(MODEL_PATH)


@cache_data_decorator
def get_panel_data():
    return pd.read_csv(PANEL_PATH, dtype={"H3_INDEX": str, "ANO_SEMANA": str})


@cache_data_decorator
def get_hourly_data():
    return load_hourly_profile_df(HOURLY_PATH)


@cache_data_decorator
def get_metadata():
    panel = get_panel_data()
    hourly_df = get_hourly_data()
    return build_metadata(panel, hourly_df)


@cache_data_decorator
def get_base_predictions(week_num: int):
    model = get_model()
    metadata = get_metadata()
    n_hex = metadata["n_hexagons"]
    X = pd.DataFrame({
        "H3_CODE": np.arange(n_hex, dtype=int),
        "SEMANA_NUM": np.full(n_hex, week_num, dtype=int),
    })
    return model.predict_proba(X)[:, 1]


def classify_risk_tier(scores: pd.Series) -> pd.Series:
    return pd.Series(
        np.select(
            [
                scores >= 0.80,
                scores >= 0.68,
                scores >= 0.52,
                scores >= 0.36,
            ],
            [
                "Critico (Hotspot Prioritario)",
                "Alto (Corredor de Atencao)",
                "Medio (Incidencia Moderada)",
                "Moderado-Baixo",
            ],
            default="Baixo / Residual",
        ),
        index=scores.index,
    )


def inject_custom_css():
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #334155 100%);
            border-radius: 12px;
            padding: 20px 26px;
            margin-bottom: 18px;
            border: 1px solid #334155;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.12);
            color: #f8fafc;
        }
        .hero-badge-row {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
            margin-bottom: 8px;
        }
        .hero-badge {
            background-color: rgba(249, 115, 22, 0.18);
            color: #fdba74;
            border: 1px solid rgba(251, 146, 60, 0.4);
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            padding: 3px 10px;
            border-radius: 999px;
            text-transform: uppercase;
        }
        .hero-badge-sec {
            background-color: rgba(56, 189, 248, 0.15);
            color: #bae6fd;
            border: 1px solid rgba(56, 189, 248, 0.35);
            font-size: 0.74rem;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 999px;
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #ffffff;
            margin: 0 0 6px 0;
            line-height: 1.25;
        }
        .hero-subtitle {
            font-size: 0.92rem;
            color: #cbd5e1;
            margin: 0;
            line-height: 1.45;
        }
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 12px;
            margin-bottom: 14px;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 13px 16px;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.2;
            white-space: nowrap;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 5px;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .legend-card {
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            padding: 12px 18px;
            margin-bottom: 14px;
        }
        .legend-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 8px;
        }
        .legend-title {
            font-size: 0.85rem;
            font-weight: 700;
            color: #1e293b;
        }
        .legend-note {
            font-size: 0.78rem;
            color: #475569;
        }
        .legend-bar-thermal {
            height: 10px;
            border-radius: 999px;
            background: linear-gradient(90deg,
                rgba(254, 249, 195, 0.5) 0%,
                rgba(254, 235, 110, 0.85) 28%,
                rgba(251, 191, 36, 0.95) 54%,
                rgba(249, 115, 22, 0.98) 76%,
                rgba(185, 28, 28, 1.0) 100%);
            border: 1px solid #cbd5e1;
            margin-bottom: 8px;
        }
        .legend-bar-coldhot {
            height: 10px;
            border-radius: 999px;
            background: linear-gradient(90deg,
                rgb(30, 64, 175) 0%,
                rgb(14, 165, 233) 35%,
                rgb(234, 179, 8) 58%,
                rgb(249, 115, 22) 78%,
                rgb(185, 28, 28) 100%);
            border: 1px solid #cbd5e1;
            margin-bottom: 8px;
        }
        .legend-stops {
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #334155;
        }
        .legend-item {
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .swatch {
            width: 11px;
            height: 11px;
            border-radius: 50%;
            display: inline-block;
            border: 1px solid rgba(15, 23, 42, 0.2);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def build_pydeck_map(
    df_points: pd.DataFrame,
    center_lat: float,
    center_lon: float,
    zoom: float,
    tipo_camada: str,
    is_3d: bool,
    map_theme: str = "Claro",
    raio_calor: int = 75,
    df_heat_points: Optional[pd.DataFrame] = None,
):
    layers = []

    use_thermal_only = ("Termica" in tipo_camada) and ("Quente e Frio" not in tipo_camada) and ("Hibrido" not in tipo_camada)
    use_cold_hot = not use_thermal_only
    has_hex_layer = ("Hibrido" in tipo_camada) or ("Hexagonal" in tipo_camada) or ("Combinadas" in tipo_camada)
    has_heat_layer = (("Hibrido" in tipo_camada) or ("Calor" in tipo_camada)) and not (has_hex_layer and is_3d)
    is_hybrid = has_hex_layer and has_heat_layer

    if has_heat_layer:
        heat_source = df_heat_points if df_heat_points is not None else df_points
        if all(c in heat_source.columns for c in ("LONGITUDE", "LATITUDE", "ELEVACAO")):
            heat_source = heat_source[["LONGITUDE", "LATITUDE", "ELEVACAO"]]

        if is_hybrid:
            heatmap_colors = [
                [30, 64, 175, 0],
                [14, 165, 233, 28],
                [250, 204, 21, 80],
                [249, 115, 22, 130],
                [220, 38, 38, 175],
                [185, 28, 28, 210],
            ]
            heat_intensity = 0.45
            heat_threshold = 0.08
        else:
            heatmap_colors = [
                [30, 64, 175, 0],
                [30, 64, 175, 80],
                [14, 165, 233, 135],
                [250, 204, 21, 175],
                [249, 115, 22, 210],
                [185, 28, 28, 240],
            ]
            heat_intensity = 0.55
            heat_threshold = 0.05

        heat_layer = pdk.Layer(
            "HeatmapLayer",
            data=heat_source,
            get_position="[LONGITUDE, LATITUDE]",
            get_weight="ELEVACAO",
            radius_pixels=raio_calor,
            intensity=heat_intensity,
            threshold=heat_threshold,
            color_range=heatmap_colors,
            pickable=False,
        )
        layers.append(heat_layer)

    if has_hex_layer:
        if use_cold_hot or "COR_TERM_R" not in df_points.columns:
            fill_expr = "[COR_R, COR_G, COR_B, COR_A]"
        else:
            fill_expr = "[COR_TERM_R, COR_TERM_G, COR_TERM_B, COR_TERM_A]"

        h3_layer = pdk.Layer(
            "H3HexagonLayer",
            data=df_points,
            get_hexagon="H3_INDEX",
            get_fill_color=fill_expr,
            opacity=0.72 if is_hybrid else 0.92,
            extruded=is_3d,
            elevation_scale=1.2 if is_3d else 0,
            get_elevation="ELEVACAO" if is_3d else "0",
            coverage=0.95 if use_cold_hot else 0.97,
            stroked=False,
            pickable=True,
            auto_highlight=True,
        )
        layers.append(h3_layer)

    tooltip = {
        "html": (
            "<div style='font-family: system-ui, sans-serif; line-height: 1.45;'>"
            "<div style='font-weight: 700; font-size: 13px; color: #fdba74; margin-bottom: 4px; "
            "border-bottom: 1px solid #334155; padding-bottom: 4px;'>"
            "Celula H3: {H3_INDEX}</div>"
            "<b>Nivel de Risco:</b> {NIVEL_RISCO}<br/>"
            "<b>Risco Horario ({HORA_SELECIONADA}h):</b> {ESCORE_HORARIO} "
            "<span style='color: #94a3b8;'>(Percentil {PERCENTIL}%)</span><br/>"
            "<b>Escore Base Semanal:</b> {ESCORE_BASE}<br/>"
            "<b>Ocorrencias SSP-SP (2019-2023):</b> {CRIMES_2023} registros<br/>"
            "<b>Coordenadas:</b> {LATITUDE}, {LONGITUDE}"
            "</div>"
        ),
        "style": {
            "backgroundColor": "#0f172a",
            "color": "#f8fafc",
            "fontSize": "12px",
            "padding": "12px 14px",
            "borderRadius": "8px",
            "border": "1px solid #334155",
            "boxShadow": "0 8px 20px rgba(0,0,0,0.35)",
        },
    }

    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=zoom,
        pitch=45 if is_3d else 0,
        bearing=0,
    )

    style_choice = pdk.map_styles.CARTO_DARK if map_theme == "Escuro" else pdk.map_styles.CARTO_LIGHT

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        tooltip=tooltip,
        map_style=style_choice,
    )


def main():
    inject_custom_css()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge-row">
                <span class="hero-badge">Sprint 4 • Evolucao do MVP</span>
                <span class="hero-badge-sec">Malha Hierarquica Uber H3 (55.970 Celulas)</span>
                <span class="hero-badge-sec">Base Historica Completa SSP-SP (2019–2023 • 1,08M Registros)</span>
            </div>
            <div class="hero-title">Sistema de Predicao de Risco de Furtos e Roubos de Veiculos — Estado de Sao Paulo</div>
            <div class="hero-subtitle">
                Painel tatico-operacional de apoio a decisao policial para alocacao inteligente de patrulhamento,
                combinando inferencia probabilistica semanal (Random Forest treinado em 2019–2023) com densidade
                espacial empirica e sazonalidade horaria por turnos.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for path in (MODEL_PATH, PANEL_PATH):
        if not os.path.exists(path):
            st.error(f"Arquivo obrigatorio nao encontrado: {os.path.relpath(path, BASE_DIR)}")
            st.stop()

    model = get_model()
    metadata = get_metadata()

    with st.sidebar:
        st.header("Parametros Operacionais")

        data_ref = st.date_input(
            "Data de referencia",
            value=datetime.date(2023, 10, 15),
            min_value=datetime.date(2020, 1, 1),
            max_value=datetime.date(2026, 12, 31),
            help="A data e convertida automaticamente para o numero da semana do ano (0 a 53).",
        )
        semana_num = date_to_week_number(data_ref)

        turno_op = st.selectbox(
            "Turno Policial (Atalho Operacional)",
            options=[
                "Personalizado (Ajuste via Slider)",
                "Turno 1 - Madrugada (00h as 06h)",
                "Turno 2 - Manha (06h as 12h)",
                "Turno 3 - Tarde (12h as 18h)",
                "Turno 4 - Noite (18h as 24h - Pico Critico)",
            ],
            index=0,
            help="Atalho operacional validado no ciclo Lean Startup para rapida alocacao de equipes de ronda.",
        )
        hora_default = 20
        if "Madrugada" in turno_op:
            hora_default = 3
        elif "Manha" in turno_op:
            hora_default = 9
        elif "Tarde" in turno_op:
            hora_default = 15
        elif "Noite" in turno_op:
            hora_default = 21

        hora_ref = st.slider(
            "Horario de analise (0h a 23h)",
            min_value=0,
            max_value=23,
            value=hora_default,
            step=1,
            help="Modula a probabilidade semanal pelo perfil empirico das 24 horas do dia na SSP-SP.",
        )
        periodo = get_periodo_do_dia(hora_ref)
        fator_hora = metadata["hourly_factors"].get(hora_ref, 1.0)
        if fator_hora >= 1.25:
            severidade_turno = "Critico (Pico Noturno)"
            cor_alerta = "#dc2626"
        elif fator_hora >= 0.85:
            severidade_turno = "Moderado (Rotina Diurna)"
            cor_alerta = "#d97706"
        else:
            severidade_turno = "Reduzido (Vale Madrugada)"
            cor_alerta = "#0284c7"

        st.caption(
            f"Semana {semana_num} • Periodo: **{periodo}** | "
            f"Fator SSP-SP: **{fator_hora:.2f}x** ({severidade_turno})"
        )

        st.markdown("---")
        st.header("Camadas e Cartografia")

        regiao_sel = st.selectbox(
            "Polo Regional de Foco",
            options=list(SP_REGIONS.keys()),
            index=0,
            help="Centraliza o mapa diretamente no polo regional selecionado.",
        )
        regiao_params = SP_REGIONS[regiao_sel]

        tipo_camada = st.radio(
            "Estilo da visualizacao",
            options=[
                "Mapa de Calor Hibrido (Azul a Vermelho + Zonas H3)",
                "Malha Hexagonal Quente e Frio (Azul a Vermelho)",
                "Mapa de Calor Gaussiano Puro (Azul a Vermelho)",
                "Malha Hexagonal Termica (Amarelo a Vermelho)",
            ],
            index=0,
            help=(
                "O modo Hibrido combina a mancha de calor continua (Res 9) com a malha hexagonal H3 "
                "na escala Azul (baixo risco) ate Vermelho (alto risco), preservando nitidez e tooltips "
                "interativos em qualquer nivel de zoom."
            ),
        )

        granularidade_opt = st.selectbox(
            "Granularidade da Malha H3",
            options=[
                "Resolucao 8 (~460m - Bairros / Recomendada)",
                "Resolucao 7 (~1,2 km - Macro / Visao Regional)",
                "Resolucao 9 (~174m - Micro / Detalhamento Maximo)",
            ],
            index=0,
            help="Controla o tamanho dos poligonos H3 para leitura limpa em diferentes niveis de zoom.",
        )
        target_res = 8
        res_desc = "~460m"
        if "Resolucao 7" in granularidade_opt:
            target_res = 7
            res_desc = "~1,2 km"
        elif "Resolucao 9" in granularidade_opt:
            target_res = 9
            res_desc = "~174m"

        raio_calor = 75
        if ("Hibrido" in tipo_camada) or ("Calor" in tipo_camada):
            raio_calor = st.slider(
                "Raio de Difusao Termica (pixels)",
                min_value=40,
                max_value=120,
                value=75,
                step=5,
                help="Controla a suavidade da fusao gaussiana sobre os corredores de risco.",
            )

        filtro_densidade = st.selectbox(
            "Recorte de Priorizacao",
            options=[
                "Malha Completa da Regiao Selecionada",
                "Apenas Zonas de Atencao e Criticas (Escore >= 0.55)",
                "Top 15.000 maiores escores",
                "Top 5.000 maiores escores",
                "Top 2.500 maiores escores",
                "Personalizado via Slider",
                "Filtrar por escore minimo",
            ],
            index=0,
            help="Permite visualizar desde a malha estadual completa ate recortes taticos priorizados.",
        )

        n_top = metadata["n_hexagons"]
        score_min = 0.0
        if filtro_densidade == "Personalizado via Slider":
            n_top = st.slider(
                "Quantidade maxima de celulas",
                min_value=500,
                max_value=metadata["n_hexagons"],
                value=min(10000, metadata["n_hexagons"]),
                step=500,
            )
        elif filtro_densidade == "Filtrar por escore minimo":
            score_min = st.slider("Escore horario minimo", 0.25, 0.85, 0.55, 0.05)

        mapa_3d = st.checkbox("Extrusao Topografica 3D (Elevacao por Hotspot)", value=False)

        tema_mapa = st.selectbox(
            "Tema Cartografico Base",
            options=["Claro (Carto Positron)", "Escuro (Carto Dark Matter)"],
            index=0,
            help="Alterna entre o mapa base claro executivo e o modo noturno de alto contraste.",
        )
        map_theme = "Escuro" if "Escuro" in tema_mapa else "Claro"

    aba_mapa, aba_consulta, aba_modelo = st.tabs([
        "Mapa Tatico de Risco",
        "Inspecao Pontual por Coordenada",
        "Arquitetura e Metricas do Modelo",
    ])

    base_scores = get_base_predictions(semana_num)

    with aba_mapa:
        df_preds_res9 = predict_all_hexagons(
            model=model,
            metadata=metadata,
            week_num=semana_num,
            hour=hora_ref,
            base_scores=base_scores,
        )
        df_preds_res9["NIVEL_RISCO"] = classify_risk_tier(df_preds_res9["ESCORE_HORARIO"])

        if target_res < 9:
            df_preds = aggregate_h3_dataframe(df_preds_res9, target_res=target_res)
            df_preds["NIVEL_RISCO"] = classify_risk_tier(df_preds["ESCORE_HORARIO"])
        else:
            df_preds = df_preds_res9

        total_cells = len(df_preds)
        if filtro_densidade == "Filtrar por escore minimo":
            df_display = df_preds[df_preds["ESCORE_HORARIO"] >= score_min].copy()
            if df_display.empty:
                st.warning("Nenhum hexagono atende ao limiar especificado. Exibindo os 500 maiores.")
                df_display = df_preds.sort_values("ESCORE_HORARIO", ascending=False).head(min(500, total_cells)).copy()
        elif filtro_densidade == "Apenas Zonas de Atencao e Criticas (Escore >= 0.55)":
            df_display = df_preds[df_preds["ESCORE_HORARIO"] >= 0.55].copy()
        elif filtro_densidade == "Top 15.000 maiores escores":
            df_display = df_preds.sort_values("ESCORE_HORARIO", ascending=False).head(min(15000, total_cells)).copy()
        elif filtro_densidade == "Top 5.000 maiores escores":
            df_display = df_preds.sort_values("ESCORE_HORARIO", ascending=False).head(min(5000, total_cells)).copy()
        elif filtro_densidade == "Top 2.500 maiores escores":
            df_display = df_preds.sort_values("ESCORE_HORARIO", ascending=False).head(min(2500, total_cells)).copy()
        elif filtro_densidade == "Personalizado via Slider":
            df_display = df_preds.sort_values("ESCORE_HORARIO", ascending=False).head(min(n_top, total_cells)).copy()
        else:
            df_display = df_preds

        # Para a camada HeatmapLayer, utilizamos sempre os pontos densos da Resolucao 9
        # sincronizados com o recorte de priorizacao ativo (filtro_densidade).
        if filtro_densidade == "Malha Completa da Regiao Selecionada":
            df_heat_res9 = df_preds_res9[df_preds_res9["CRIMES_2023"] >= 5]
        elif target_res == 9:
            df_heat_res9 = df_display
        else:
            selected_parents = set(df_display["H3_INDEX"])
            parent_col = [h3.cell_to_parent(h, target_res) for h in df_preds_res9["H3_INDEX"]]
            mask_parent = pd.Series(parent_col, index=df_preds_res9.index).isin(selected_parents)
            df_heat_res9 = df_preds_res9[mask_parent & (df_preds_res9["CRIMES_2023"] >= 5)]
            if df_heat_res9.empty:
                df_heat_res9 = df_preds_res9[mask_parent]

        n_criticos = int((df_display["ESCORE_HORARIO"] >= 0.80).sum())
        pct_criticos = (n_criticos / max(len(df_display), 1)) * 100.0
        n_altos = int(((df_display["ESCORE_HORARIO"] >= 0.68) & (df_display["ESCORE_HORARIO"] < 0.80)).sum())
        pct_altos = (n_altos / max(len(df_display), 1)) * 100.0

        str_total = f"{len(df_display):,}".replace(",", ".")
        str_criticos = f"{n_criticos:,}".replace(",", ".")
        str_altos = f"{n_altos:,}".replace(",", ".")

        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card" style="border-top: 3px solid #3b82f6;">
                    <div class="kpi-label">Celulas na Visualizacao</div>
                    <div class="kpi-value">{str_total}</div>
                    <div class="kpi-sub">Malha H3 Res {target_res} ({res_desc})</div>
                </div>
                <div class="kpi-card" style="border-top: 3px solid #dc2626;">
                    <div class="kpi-label">Hotspots Criticos no Turno</div>
                    <div class="kpi-value" style="color: #b91c1c;">{str_criticos} <span style="font-size: 0.95rem; font-weight: 600;">({pct_criticos:.1f}%)</span></div>
                    <div class="kpi-sub">Risco horario &ge; 0.80 (Prioridade Maxima)</div>
                </div>
                <div class="kpi-card" style="border-top: 3px solid #ea580c;">
                    <div class="kpi-label">Corredores de Atencao Alta</div>
                    <div class="kpi-value" style="color: #c2410c;">{str_altos} <span style="font-size: 0.95rem; font-weight: 600;">({pct_altos:.1f}%)</span></div>
                    <div class="kpi-sub">Risco horario entre 0.68 e 0.80</div>
                </div>
                <div class="kpi-card" style="border-top: 3px solid #0f172a;">
                    <div class="kpi-label">Janela Operacional</div>
                    <div class="kpi-value">Sem. {semana_num} • {hora_ref:02d}:00h</div>
                    <div class="kpi-sub">Data: {data_ref.strftime('%d/%m/%Y')} ({periodo})</div>
                </div>
                <div class="kpi-card" style="border-top: 3px solid {cor_alerta};">
                    <div class="kpi-label">Fator Horario SSP-SP</div>
                    <div class="kpi-value" style="color: {cor_alerta};">{fator_hora:.2f}x</div>
                    <div class="kpi-sub">{severidade_turno}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        use_thermal_legend = ("Termica" in tipo_camada) and ("Quente e Frio" not in tipo_camada) and ("Hibrido" not in tipo_camada)
        if use_thermal_legend:
            st.markdown(
                """
                <div class="legend-card">
                    <div class="legend-header">
                        <span class="legend-title">Escala Termica Continua de Risco (Amarelo a Vermelho • Calibrada para Hotspots)</span>
                        <span class="legend-note">Passe o cursor sobre o mapa para inspecionar cada celula H3</span>
                    </div>
                    <div class="legend-bar-thermal"></div>
                    <div class="legend-stops">
                        <span class="legend-item"><span class="swatch" style="background: #fef9c3;"></span>Baixo / Residual (&lt; 0.36)</span>
                        <span class="legend-item"><span class="swatch" style="background: #fde047;"></span>Moderado-Baixo (0.36 – 0.52)</span>
                        <span class="legend-item"><span class="swatch" style="background: #f59e0b;"></span>Medio / Atencao (0.52 – 0.68)</span>
                        <span class="legend-item"><span class="swatch" style="background: #ea580c;"></span>Alto / Corredor Arterial (0.68 – 0.80)</span>
                        <span class="legend-item"><span class="swatch" style="background: #b91c1c;"></span>Hotspot Critico (&ge; 0.80)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="legend-card">
                    <div class="legend-header">
                        <span class="legend-title">Escala Termica Quente e Frio (Azul para Baixo Risco &rarr; Vermelho para Hotspot Critico)</span>
                        <span class="legend-note">Passe o cursor sobre o mapa para inspecionar cada celula H3</span>
                    </div>
                    <div class="legend-bar-coldhot"></div>
                    <div class="legend-stops">
                        <span class="legend-item"><span class="swatch" style="background: #1e40af;"></span>Azul (Risco Baixo &lt; 0.36)</span>
                        <span class="legend-item"><span class="swatch" style="background: #0ea5e9;"></span>Ciano (Moderado-Baixo 0.36 – 0.52)</span>
                        <span class="legend-item"><span class="swatch" style="background: #eab308;"></span>Ambar (Risco Medio 0.52 – 0.68)</span>
                        <span class="legend-item"><span class="swatch" style="background: #f97316;"></span>Laranja (Risco Alto 0.68 – 0.80)</span>
                        <span class="legend-item"><span class="swatch" style="background: #b91c1c;"></span>Vermelho (Hotspot Critico &ge; 0.80)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        deck = build_pydeck_map(
            df_points=df_display,
            center_lat=regiao_params["lat"],
            center_lon=regiao_params["lon"],
            zoom=regiao_params["zoom"],
            tipo_camada=tipo_camada,
            is_3d=mapa_3d,
            map_theme=map_theme,
            raio_calor=raio_calor,
            df_heat_points=df_heat_res9,
        )
        st.pydeck_chart(deck, use_container_width=True)

        col_g1, col_g2 = st.columns([1.15, 1.0])
        with col_g1:
            st.subheader("Sazonalidade Horaria no Estado de Sao Paulo (SSP-SP)")
            st.write(
                "Distribuicao empirica de furtos e roubos de veiculos ao longo das 24 horas do dia "
                f"(1.081.817 registros consolidados entre 2019 e 2023). O horario selecionado (**{hora_ref:02d}:00h**) concentra "
                f"**{metadata['hourly_df'].iloc[hora_ref]['PROPORCAO']*100:.2f}%** do volume diario."
            )
            chart_df = metadata["hourly_df"][["HORA", "PROPORCAO"]].copy()
            chart_df["PERCENTUAL"] = np.round(chart_df["PROPORCAO"] * 100.0, 2)
            chart_df = chart_df.set_index("HORA")
            st.bar_chart(chart_df["PERCENTUAL"], color="#ea580c")

        with col_g2:
            st.subheader("Distribuicao da Malha por Nivel de Risco no Turno")
            st.write(
                f"Proporcao das **{str_total}** celulas exibidas (Res {target_res}) segundo a "
                f"classificacao de criticidade para as **{hora_ref:02d}:00h** ({periodo})."
            )
            ordem_niveis = [
                "Baixo / Residual",
                "Moderado-Baixo",
                "Medio (Incidencia Moderada)",
                "Alto (Corredor de Atencao)",
                "Critico (Hotspot Prioritario)",
            ]
            contagem_niveis = (
                df_display["NIVEL_RISCO"]
                .value_counts()
                .reindex(ordem_niveis, fill_value=0)
                .rename("Celulas_H3")
            )
            st.bar_chart(contagem_niveis, color="#b91c1c")

        st.subheader("Zonas Prioritarias para Alocacao de Patrulhamento Ostensivo")
        cols_export = [
            "H3_INDEX",
            "NIVEL_RISCO",
            "LATITUDE",
            "LONGITUDE",
            "ESCORE_BASE",
            "ESCORE_HORARIO",
            "PERCENTIL",
            "CRIMES_2023",
            "CLASSE_PREVISTA",
        ]
        tabela_export = df_display.sort_values("ESCORE_HORARIO", ascending=False)[cols_export].copy()
        tabela_export = tabela_export.rename(columns={
            "H3_INDEX": "Hexagono_H3",
            "NIVEL_RISCO": "Nivel_de_Risco",
            "LATITUDE": "Latitude",
            "LONGITUDE": "Longitude",
            "ESCORE_BASE": "Escore_Base_Semanal",
            "ESCORE_HORARIO": f"Risco_Horario_{hora_ref:02d}h",
            "PERCENTIL": "Percentil_Estadual",
            "CRIMES_2023": "Ocorrencias_Historicas",
            "CLASSE_PREVISTA": "Classe_Prevista",
        })

        st.dataframe(tabela_export.head(50), hide_index=True, use_container_width=True)

        csv_data = tabela_export.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Baixar Relatorio Operacional de Risco em CSV",
            data=csv_data,
            file_name=f"relatorio_risco_sp_semana_{semana_num}_hora_{hora_ref:02d}.csv",
            mime="text/csv",
        )

    with aba_consulta:
        st.subheader("Inspecao Pontual por Coordenada Geografica (WGS84)")
        st.write(
            "Informe a latitude e a longitude para converter o ponto no identificador hexagonal "
            "correspondente (Uber H3 resolucao 9) e inspecionar a curva de risco ao longo das 24 horas."
        )

        locais_predefinidos = {
            "Personalizado": None,
            "Praca da Se (Centro - Sao Paulo)": (-23.550520, -46.633308),
            "Avenida Paulista (Bela Vista - Sao Paulo)": (-23.561414, -46.655881),
            "Terminal Rodoviario Tiete (Santana - Sao Paulo)": (-23.516248, -46.625345),
            "Centro de Campinas (Largo do Rosario)": (-22.905624, -47.060833),
            "Porto de Santos (Baixada Santista)": (-23.961840, -46.332210),
            "Centro de Ribeirao Preto (Praca XV de Novembro)": (-21.176720, -47.810840),
            "Centro de Sao Jose dos Campos": (-23.189610, -45.884120),
        }

        col_pre, _ = st.columns([2, 2])
        with col_pre:
            ponto_escolhido = st.selectbox("Pontos de Referencia em SP", list(locais_predefinidos.keys()))

        if locais_predefinidos[ponto_escolhido] is not None:
            default_lat, default_lon = locais_predefinidos[ponto_escolhido]
        else:
            default_lat, default_lon = -23.550520, -46.633308

        col_lat, col_lon = st.columns(2)
        with col_lat:
            input_lat = st.number_input(
                "Latitude (WGS84)",
                value=float(default_lat),
                format="%.6f",
                step=0.001,
                help="Valores validos para o Estado de SP: entre -25.5 e -19.5",
            )
        with col_lon:
            input_lon = st.number_input(
                "Longitude (WGS84)",
                value=float(default_lon),
                format="%.6f",
                step=0.001,
                help="Valores validos para o Estado de SP: entre -53.5 e -44.0",
            )

        if not is_in_sp_bbox(input_lat, input_lon):
            st.error(
                "As coordenadas informadas estao fora dos limites geograficos do Estado de Sao Paulo "
                "(Latitude entre -25.5 e -19.5, Longitude entre -53.5 e -44.0). "
                "O modelo opera exclusivamente sobre celulas do Estado de Sao Paulo."
            )
        else:
            res_consulta = query_location(
                model=model,
                metadata=metadata,
                lat=input_lat,
                lon=input_lon,
                week_num=semana_num,
                hour=hora_ref,
                all_scores_cache=base_scores,
            )

            h3_cell = res_consulta["h3_index"]
            st.markdown(f"**Indice H3 Resolucao 9:** `{h3_cell}`")

            if not res_consulta["in_domain_2023"]:
                st.warning(
                    "Aviso de dominio estatistico: Este hexagono H3 nao possui registros de furtos ou "
                    "roubos de veiculos na serie historica (2019 a 2023). Celulas sem historico encontram-se "
                    "fora do dominio amostral do modelo treinado."
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Escore Base Semanal", "0.0000 (Sem historico)")
                m2.metric(f"Risco Horario ({hora_ref:02d}h)", "0.0000 (Sem historico)")
                m3.metric("Percentil Estadual", "0.0% (Fora do dominio)")
                m4.metric("Ocorrencias (2019-2023)", f"{res_consulta['crimes_2023']}")
            else:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Escore Base Semanal", f"{res_consulta['score_base']:.4f}")
                m2.metric(f"Risco Horario ({hora_ref:02d}h)", f"{res_consulta['score_hourly']:.4f}")
                m3.metric("Percentil Estadual", f"{res_consulta['percentile']:.1f}%")
                m4.metric("Ocorrencias (2019-2023)", f"{res_consulta['crimes_2023']}")

                st.write(
                    f"**Classificacao Prevista:** "
                    f"{'Risco Elevado (Classe 1)' if res_consulta['classe_prevista'] == 1 else 'Risco Reduzido (Classe 0)'} "
                    f"(limiar decisorio padrao 0.50)."
                )

            therm_c = get_thermal_color(res_consulta["score_hourly"], 0.0, 1.0)
            nivel_ponto = classify_risk_tier(pd.Series([res_consulta["score_hourly"]])).iloc[0]

            df_single_point = pd.DataFrame([{
                "H3_INDEX": h3_cell,
                "LATITUDE": res_consulta["center_lat"],
                "LONGITUDE": res_consulta["center_lon"],
                "ESCORE_BASE": res_consulta["score_base"],
                "ESCORE_HORARIO": res_consulta["score_hourly"],
                "PERCENTIL": res_consulta["percentile"],
                "CRIMES_2023": res_consulta["crimes_2023"],
                "CLASSE_PREVISTA": res_consulta["classe_prevista"],
                "HORA_SELECIONADA": hora_ref,
                "NIVEL_RISCO": nivel_ponto,
                "COR_R": res_consulta["color"][0],
                "COR_G": res_consulta["color"][1],
                "COR_B": res_consulta["color"][2],
                "COR_A": max(res_consulta["color"][3], 180),
                "COR_TERM_R": therm_c[0],
                "COR_TERM_G": therm_c[1],
                "COR_TERM_B": therm_c[2],
                "COR_TERM_A": max(therm_c[3], 180) if res_consulta["in_domain_2023"] else 160,
                "ELEVACAO": 500.0,
            }])

            camada_ponto = (
                "Malha Hexagonal Termica (Amarelo a Vermelho)"
                if use_thermal_legend
                else "Malha Hexagonal Quente e Frio (Azul a Vermelho)"
            )
            single_deck = build_pydeck_map(
                df_points=df_single_point,
                center_lat=res_consulta["center_lat"],
                center_lon=res_consulta["center_lon"],
                zoom=14.0,
                tipo_camada=camada_ponto,
                is_3d=False,
                map_theme=map_theme,
            )
            st.pydeck_chart(single_deck, use_container_width=True)

            if res_consulta["in_domain_2023"]:
                st.subheader("Curva Diurna de Risco Estimado (24 Horas) para esta Celula")
                df_curve = pd.DataFrame(res_consulta["hourly_curve"]).set_index("HORA")
                st.line_chart(df_curve["ESCORE_AJUSTADO"], color="#ea580c")

    with aba_modelo:
        st.subheader("Documentacao Tecnica e Evolucao na Sprint 4")
        st.write(
            "O sistema combina o artefato preditivo baseline (RandomForestClassifier) treinado sobre "
            "toda a serie historica disponivel da SSP-SP (2019 a 2023) com indexacao espacial "
            "hierarquica multi-resolucao Uber H3 e modulacao empirica por turnos operacionais."
        )

        st.markdown(
            """
            **Evolucoes Implementadas na Sprint 4**
            - **Treinamento sobre a Serie Historica Completa (2019–2023):** Consolidacao dos 119 arquivos brutos mensais da SSP-SP (1.200.478 registros brutos; 1.059.218 ocorrencias georreferenciadas validas em 55.970 celulas H3 e 265 semanas), elevando o ROC-AUC no conjunto de teste temporal para **0,7358** (Recall Classe 1 = **0,69**).
            - **Seletor de Turnos Policiais Operacionais:** Atalhos taticos diretos (Madrugada, Manha, Tarde e Noite/Pico Critico) validados no ciclo Lean Startup para apoiar o planejamento de rondas.
            - **Calibracao Espaco-Temporal e Escala Quente e Frio (Azul a Vermelho):** Integracao entre a probabilidade semanal do modelo Random Forest, a densidade empirica logaritmica de sinistros (`CRIMES_2023`) e o fator multiplicativo horario da SSP-SP em escala termica Azul (baixo risco) a Vermelho (hotspot critico).
            - **Renderizacao Hibrida Multi-Resolucao (H3 Res 7, 8 e 9):** Combina mancha termica continua de alta densidade (Res 9) sobre zonas poligonais H3 (Res 8) na progressao Azul a Vermelho, preservando nitidez e inspecao interativa em qualquer nivel de zoom.

            **Especificacoes do Artefato Baseline**
            - **Algoritmo:** RandomForestClassifier (scikit-learn)
            - **Hiperparametros:** n_estimators=50, max_depth=5, class_weight='balanced', random_state=42
            - **Artefato Serializado:** `models/baseline.joblib`
            - **Atributos Preditivos (Features):**
              1. `H3_CODE`: Codigo ordinal associado a posicao do identificador hexagonal na lista ordenada de 55.970 celulas H3 unicas do Estado de Sao Paulo (2019–2023).
              2. `SEMANA_NUM`: Numero da semana do ano correspondente a data de analise (padrao strftime '%U', de 0 a 53).
            - **Metricas no Conjunto de Teste Temporal (80/20 sobre 14,83 milhoes de observacoes):** ROC-AUC = 0,7358 | Recall (Classe 1) = 0,69 | Acuracia = 0,67.
            """
        )


if __name__ == "__main__":
    main()
