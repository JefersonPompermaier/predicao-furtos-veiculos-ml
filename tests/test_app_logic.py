import unittest
import pandas as pd
import numpy as np

from app.main import build_pydeck_map, classify_risk_tier, get_periodo_do_dia
from src.model_service import (
    aggregate_h3_dataframe,
    load_model,
    load_hourly_profile_df,
    build_metadata,
    predict_all_hexagons,
    query_location,
    date_to_week_number,
)
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "baseline.joblib")
PANEL_PATH = os.path.join(BASE_DIR, "data", "SP", "processed", "painel_h3_semanal.csv")
HOURLY_PATH = os.path.join(BASE_DIR, "data", "SP", "processed", "perfil_horario.csv")


class TestAppLogic(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = load_model(MODEL_PATH)
        cls.panel = pd.read_csv(PANEL_PATH, dtype={"H3_INDEX": str, "ANO_SEMANA": str})
        cls.hourly_df = load_hourly_profile_df(HOURLY_PATH)
        cls.metadata = build_metadata(cls.panel, cls.hourly_df)

    def test_get_periodo_do_dia(self):
        self.assertEqual(get_periodo_do_dia(0), "Madrugada")
        self.assertEqual(get_periodo_do_dia(5), "Madrugada")
        self.assertEqual(get_periodo_do_dia(6), "Manha")
        self.assertEqual(get_periodo_do_dia(11), "Manha")
        self.assertEqual(get_periodo_do_dia(12), "Tarde")
        self.assertEqual(get_periodo_do_dia(17), "Tarde")
        self.assertEqual(get_periodo_do_dia(18), "Noite")
        self.assertEqual(get_periodo_do_dia(23), "Noite")

    def test_extreme_weeks(self):
        # Week 0
        df_w0 = predict_all_hexagons(self.model, self.metadata, week_num=0, hour=12)
        self.assertEqual(len(df_w0), 55970)
        self.assertTrue((df_w0["ESCORE_BASE"] >= 0.0).all())

        # Week 53
        df_w53 = predict_all_hexagons(self.model, self.metadata, week_num=53, hour=12)
        self.assertEqual(len(df_w53), 55970)
        self.assertTrue((df_w53["ESCORE_BASE"] >= 0.0).all())

    def test_csv_export_format(self):
        df_preds = predict_all_hexagons(self.model, self.metadata, week_num=30, hour=19)
        cols_export = [
            "H3_INDEX", "LATITUDE", "LONGITUDE",
            "ESCORE_BASE", "ESCORE_HORARIO", "PERCENTIL",
            "CRIMES_2023", "CLASSE_PREVISTA"
        ]
        subset = df_preds[cols_export].head(100)
        csv_bytes = subset.to_csv(index=False).encode("utf-8")
        self.assertGreater(len(csv_bytes), 1000)
        self.assertTrue(csv_bytes.startswith(b"H3_INDEX,LATITUDE,LONGITUDE"))

    def test_unknown_hexagon_query(self):
        # Coordinates in the middle of Atlantic ocean or Amazon
        # Lat -3.0, Lon -60.0 (Manaus area)
        res = query_location(self.model, self.metadata, -3.0, -60.0, week_num=10, hour=15)
        self.assertFalse(res["in_sp_bbox"])
        self.assertFalse(res["in_domain_2023"])
        self.assertIsNone(res["h3_code"])
        self.assertEqual(res["crimes_2023"], 0)
        self.assertGreaterEqual(res["score_base"], 0.0)

    def test_build_pydeck_map_modes(self):
        df_res9 = predict_all_hexagons(self.model, self.metadata, week_num=42, hour=20).head(200).copy()
        df_res9["NIVEL_RISCO"] = classify_risk_tier(df_res9["ESCORE_HORARIO"])
        df_res8 = aggregate_h3_dataframe(df_res9, target_res=8)
        df_res8["NIVEL_RISCO"] = classify_risk_tier(df_res8["ESCORE_HORARIO"])

        # Hybrid 2D should have 2 layers (HeatmapLayer + H3HexagonLayer with Red-to-Blue fill color)
        deck_hyb_2d = build_pydeck_map(
            df_points=df_res8,
            center_lat=-23.55,
            center_lon=-46.63,
            zoom=10.5,
            tipo_camada="Mapa de Calor Hibrido (Azul a Vermelho + Zonas H3)",
            is_3d=False,
            df_heat_points=df_res9,
        )
        self.assertEqual(len(deck_hyb_2d.layers), 2)
        self.assertEqual(deck_hyb_2d.layers[0].type, "HeatmapLayer")
        self.assertEqual(deck_hyb_2d.layers[1].type, "H3HexagonLayer")
        self.assertAlmostEqual(deck_hyb_2d.layers[1].opacity, 0.72)
        self.assertIn("[COR_R, COR_G, COR_B, COR_A]", str(deck_hyb_2d.layers[1].get_fill_color))
        # Outer threshold stop must have alpha == 0 so isolated Gaussian kernels never draw step-function blue rings
        hyb_colors = deck_hyb_2d.layers[0].color_range
        self.assertEqual(hyb_colors[0][3], 0)
        self.assertGreater(hyb_colors[0][2], hyb_colors[0][0])  # Low stop is Blue
        self.assertGreater(hyb_colors[-1][0], hyb_colors[-1][2])  # High stop is Red

        # Pure Gaussian Heatmap mode should also start at alpha == 0 and progress from Blue to Red
        deck_gauss = build_pydeck_map(
            df_points=df_res8,
            center_lat=-23.55,
            center_lon=-46.63,
            zoom=10.5,
            tipo_camada="Mapa de Calor Gaussiano Puro (Azul a Vermelho)",
            is_3d=False,
            df_heat_points=df_res9,
        )
        self.assertEqual(len(deck_gauss.layers), 1)
        self.assertEqual(deck_gauss.layers[0].type, "HeatmapLayer")
        gauss_colors = deck_gauss.layers[0].color_range
        self.assertEqual(gauss_colors[0][3], 0)
        self.assertGreater(gauss_colors[1][2], gauss_colors[1][0])  # Blue low density
        self.assertGreater(gauss_colors[-1][0], gauss_colors[-1][2])  # Red high density

        # Hybrid 3D should suppress 2D screen-space HeatmapLayer to avoid floating 2D blur over 3D columns
        deck_hyb_3d = build_pydeck_map(
            df_points=df_res8,
            center_lat=-23.55,
            center_lon=-46.63,
            zoom=10.5,
            tipo_camada="Mapa de Calor Hibrido (Azul a Vermelho + Zonas H3)",
            is_3d=True,
            df_heat_points=df_res9,
        )
        self.assertEqual(len(deck_hyb_3d.layers), 1)
        self.assertEqual(deck_hyb_3d.layers[0].type, "H3HexagonLayer")


if __name__ == "__main__":
    unittest.main()
