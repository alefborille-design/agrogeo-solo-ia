"""
AgroGeo Solo IA - MVP
Aplicativo Streamlit para interpolação geoestatística de análises de solo por talhão.

Entradas:
- Shapefile do talhão em .zip
- Excel com coordenadas e atributos de solo
- Opcional: segundo Excel com análises de solo para unir por uma chave

Saídas:
- Ranking de métodos por validação cruzada
- Mapa interpolado dentro do polígono do talhão
- CSV dos pontos limpos, métricas e GeoTIFF do mapa interpolado

Execute:
streamlit run app.py
"""

from __future__ import annotations

import io
import math
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import Point
from shapely.prepared import prep
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut

try:
    from pykrige.ok import OrdinaryKriging
    PYKRIGE_AVAILABLE = True
except Exception:
    OrdinaryKriging = None
    PYKRIGE_AVAILABLE = False

try:
    import rasterio
    from rasterio.transform import from_origin
    RASTERIO_AVAILABLE = True
except Exception:
    rasterio = None
    from_origin = None
    RASTERIO_AVAILABLE = False


# -----------------------------
# Configuração visual do app
# -----------------------------
st.set_page_config(page_title="AgroGeo Solo IA", layout="wide")
st.title("🌱 AgroGeo Solo IA — análise geoestatística de solo por talhão")
st.caption(
    "Upload do talhão + pontos de análise de solo → limpeza de dados → comparação de métodos → mapa interpolado."
)


# -----------------------------
# Estruturas auxiliares
# -----------------------------
@dataclass
class Candidate:
    label: str
    method: str
    params: Dict[str, Any]


@dataclass
class CVResult:
    label: str
    method: str
    params: Dict[str, Any]
    rmse: float
    mae: float
    r2: float
    n_folds: int
    error: Optional[str] = None


# -----------------------------
# Leitura de arquivos
# -----------------------------
def read_shapefile_zip(uploaded_zip) -> gpd.GeoDataFrame:
    """Lê um shapefile enviado como .zip."""
    with tempfile.TemporaryDirectory() as tmpdir:
        zpath = Path(tmpdir) / "talhao.zip"
        zpath.write_bytes(uploaded_zip.getvalue())

        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(tmpdir)

        shp_files = list(Path(tmpdir).rglob("*.shp"))
        if not shp_files:
            raise ValueError("O .zip não contém arquivo .shp. Envie o shapefile completo compactado em .zip.")

        gdf = gpd.read_file(shp_files[0])
        if gdf.empty:
            raise ValueError("O shapefile foi lido, mas está vazio.")

        # Mantém apenas polígonos/multipolígonos
        polygon_mask = gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
        gdf = gdf.loc[polygon_mask].copy()
        if gdf.empty:
            raise ValueError("O shapefile precisa conter polígono(s) do talhão.")

        return gdf


def read_excel_first_sheet(uploaded_file) -> pd.DataFrame:
    """Lê a primeira aba de um Excel."""
    return pd.read_excel(uploaded_file)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


# -----------------------------
# Geometria e CRS
# -----------------------------
def geometry_union(gdf: gpd.GeoDataFrame):
    """Compatível com versões novas e antigas do GeoPandas/Shapely."""
    try:
        return gdf.geometry.union_all()
    except Exception:
        return gdf.unary_union


def build_points_gdf(df: pd.DataFrame, x_col: str, y_col: str, epsg: int) -> gpd.GeoDataFrame:
    clean = df.copy()
    clean[x_col] = pd.to_numeric(clean[x_col], errors="coerce")
    clean[y_col] = pd.to_numeric(clean[y_col], errors="coerce")
    clean = clean.dropna(subset=[x_col, y_col])
    geometry = gpd.points_from_xy(clean[x_col], clean[y_col])
    return gpd.GeoDataFrame(clean, geometry=geometry, crs=f"EPSG:{epsg}")


def prepare_crs(
    area_gdf: gpd.GeoDataFrame,
    points_gdf: gpd.GeoDataFrame,
    area_epsg_if_missing: Optional[int],
) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, str]:
    """Garante CRS e converte para CRS projetado para cálculo de distância."""
    area = area_gdf.copy()
    pts = points_gdf.copy()

    if area.crs is None:
        if not area_epsg_if_missing:
            raise ValueError("O shapefile não tem CRS. Informe o EPSG do shapefile.")
        area = area.set_crs(epsg=area_epsg_if_missing)

    # Trabalhar em CRS projetado é essencial para distância/krigagem.
    if area.crs.is_geographic:
        target_crs = area.estimate_utm_crs()
        if target_crs is None:
            raise ValueError("Não consegui estimar UTM. Envie dados em CRS projetado ou informe shapefile com CRS correto.")
    else:
        target_crs = area.crs

    area = area.to_crs(target_crs)
    pts = pts.to_crs(target_crs)
    return area, pts, str(target_crs)


def clip_points_to_area(points_gdf: gpd.GeoDataFrame, area_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    area_union = geometry_union(area_gdf)
    mask = points_gdf.geometry.within(area_union) | points_gdf.geometry.touches(area_union)
    return points_gdf.loc[mask].copy()


# -----------------------------
# Limpeza e transformação
# -----------------------------
def remove_outliers(
    df: pd.DataFrame,
    value_col: str,
    method: str,
    z_threshold: float = 3.5,
    iqr_factor: float = 1.5,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Remove outliers por MAD, IQR ou Z-score."""
    work = df.copy()
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work = work.dropna(subset=[value_col]).copy()

    values = work[value_col].to_numpy(dtype=float)
    keep = np.ones(len(work), dtype=bool)
    rule_text = "Sem remoção de outliers."

    if method == "MAD robusto":
        med = np.median(values)
        mad = np.median(np.abs(values - med))
        if mad == 0:
            keep = np.ones(len(work), dtype=bool)
            rule_text = "MAD = 0; nenhum outlier removido por esse critério."
        else:
            modified_z = 0.6745 * (values - med) / mad
            keep = np.abs(modified_z) <= z_threshold
            rule_text = f"MAD robusto: |z_modificado| ≤ {z_threshold}."

    elif method == "IQR":
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        low = q1 - iqr_factor * iqr
        high = q3 + iqr_factor * iqr
        keep = (values >= low) & (values <= high)
        rule_text = f"IQR: {low:.4g} ≤ valor ≤ {high:.4g}; fator {iqr_factor}."

    elif method == "Z-score clássico":
        mean = np.mean(values)
        std = np.std(values)
        if std == 0:
            keep = np.ones(len(work), dtype=bool)
            rule_text = "Desvio-padrão = 0; nenhum outlier removido por esse critério."
        else:
            z = (values - mean) / std
            keep = np.abs(z) <= z_threshold
            rule_text = f"Z-score clássico: |z| ≤ {z_threshold}."

    removed = work.loc[~keep].copy()
    cleaned = work.loc[keep].copy()
    return cleaned, removed, rule_text


def transform_values(z: np.ndarray, mode: str) -> np.ndarray:
    if mode == "log1p":
        if np.any(z <= -1):
            raise ValueError("Transformação log1p exige valores maiores que -1.")
        return np.log1p(z)
    return z


def inverse_transform_values(z: np.ndarray, mode: str) -> np.ndarray:
    if mode == "log1p":
        return np.expm1(z)
    return z


def aggregate_duplicate_coordinates(df: pd.DataFrame, x_name: str, y_name: str, value_col: str) -> pd.DataFrame:
    """Agrupa amostras exatamente no mesmo ponto pela média."""
    numeric_cols = [value_col]
    grouped = (
        df.groupby([x_name, y_name], as_index=False)[numeric_cols]
        .mean(numeric_only=True)
        .copy()
    )
    return grouped


# -----------------------------
# Modelos de interpolação
# -----------------------------
def idw_predict(
    train_xy: np.ndarray,
    train_z: np.ndarray,
    pred_xy: np.ndarray,
    power: float = 2.0,
    k: int = 12,
    eps: float = 1e-12,
) -> np.ndarray:
    k = max(1, min(k, len(train_xy)))
    tree = cKDTree(train_xy)
    dists, idx = tree.query(pred_xy, k=k)

    if k == 1:
        dists = dists.reshape(-1, 1)
        idx = idx.reshape(-1, 1)

    weights = 1.0 / np.power(dists + eps, power)
    preds = np.sum(weights * train_z[idx], axis=1) / np.sum(weights, axis=1)

    # Se o ponto previsto coincide exatamente com amostra, usa o valor real.
    exact_rows = np.any(dists <= eps, axis=1)
    if np.any(exact_rows):
        exact_idx = np.argmax(dists[exact_rows] <= eps, axis=1)
        row_indices = np.where(exact_rows)[0]
        for r, col in zip(row_indices, exact_idx):
            preds[r] = train_z[idx[r, col]]

    return preds


def rbf_predict(
    train_xy: np.ndarray,
    train_z: np.ndarray,
    pred_xy: np.ndarray,
    kernel: str = "thin_plate_spline",
    smoothing: float = 0.0,
    neighbors: Optional[int] = None,
) -> np.ndarray:
    kwargs: Dict[str, Any] = {"kernel": kernel, "smoothing": smoothing}
    if neighbors is not None and neighbors > 0:
        kwargs["neighbors"] = min(neighbors, len(train_xy))
    model = RBFInterpolator(train_xy, train_z, **kwargs)
    return np.asarray(model(pred_xy), dtype=float)


def ok_predict(
    train_xy: np.ndarray,
    train_z: np.ndarray,
    pred_xy: np.ndarray,
    variogram_model: str = "spherical",
) -> np.ndarray:
    if not PYKRIGE_AVAILABLE or OrdinaryKriging is None:
        raise RuntimeError("PyKrige não está instalado. Instale com: pip install pykrige")

    ok = OrdinaryKriging(
        train_xy[:, 0],
        train_xy[:, 1],
        train_z,
        variogram_model=variogram_model,
        verbose=False,
        enable_plotting=False,
        coordinates_type="euclidean",
        exact_values=True,
    )
    z_pred, _ = ok.execute("points", pred_xy[:, 0], pred_xy[:, 1])
    return np.asarray(z_pred, dtype=float)


def predict_candidate(
    candidate: Candidate,
    train_xy: np.ndarray,
    train_z: np.ndarray,
    pred_xy: np.ndarray,
) -> np.ndarray:
    if candidate.method == "IDW":
        return idw_predict(train_xy, train_z, pred_xy, **candidate.params)
    if candidate.method == "RBF":
        return rbf_predict(train_xy, train_z, pred_xy, **candidate.params)
    if candidate.method == "Krigagem ordinária":
        return ok_predict(train_xy, train_z, pred_xy, **candidate.params)
    raise ValueError(f"Método desconhecido: {candidate.method}")


def build_candidates(include_kriging: bool = True) -> List[Candidate]:
    candidates: List[Candidate] = []

    for power in [1.0, 1.5, 2.0, 3.0]:
        candidates.append(
            Candidate(
                label=f"IDW | potência={power}",
                method="IDW",
                params={"power": power, "k": 12},
            )
        )

    for kernel in ["linear", "thin_plate_spline", "cubic"]:
        candidates.append(
            Candidate(
                label=f"RBF | kernel={kernel}",
                method="RBF",
                params={"kernel": kernel, "smoothing": 0.0, "neighbors": 64},
            )
        )

    if include_kriging and PYKRIGE_AVAILABLE:
        for variogram in ["linear", "power", "gaussian", "spherical", "exponential"]:
            candidates.append(
                Candidate(
                    label=f"Krigagem ordinária | variograma={variogram}",
                    method="Krigagem ordinária",
                    params={"variogram_model": variogram},
                )
            )

    return candidates


def evaluate_candidate_cv(
    candidate: Candidate,
    xy: np.ndarray,
    z_original: np.ndarray,
    transform_mode: str,
    random_state: int = 42,
) -> CVResult:
    n = len(xy)
    if n < 5:
        raise ValueError("São necessários pelo menos 5 pontos para validação cruzada mínima.")

    if n <= 8:
        splitter = LeaveOneOut()
        n_folds = n
    else:
        n_splits = min(5, n)
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        n_folds = n_splits

    y_true_all: List[float] = []
    y_pred_all: List[float] = []

    z_model_all = transform_values(z_original, transform_mode)

    for train_idx, test_idx in splitter.split(xy):
        train_xy, test_xy = xy[train_idx], xy[test_idx]
        train_z = z_model_all[train_idx]
        test_z_original = z_original[test_idx]

        pred_model_scale = predict_candidate(candidate, train_xy, train_z, test_xy)
        pred_original = inverse_transform_values(pred_model_scale, transform_mode)

        y_true_all.extend(test_z_original.tolist())
        y_pred_all.extend(pred_original.tolist())

    y_true = np.asarray(y_true_all, dtype=float)
    y_pred = np.asarray(y_pred_all, dtype=float)

    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    try:
        r2 = r2_score(y_true, y_pred)
    except Exception:
        r2 = np.nan

    return CVResult(
        label=candidate.label,
        method=candidate.method,
        params=candidate.params,
        rmse=rmse,
        mae=mae,
        r2=r2,
        n_folds=n_folds,
    )


def run_model_selection(
    xy: np.ndarray,
    z: np.ndarray,
    transform_mode: str,
    include_kriging: bool,
) -> Tuple[pd.DataFrame, Candidate]:
    candidates = build_candidates(include_kriging=include_kriging)
    rows: List[Dict[str, Any]] = []
    result_by_label: Dict[str, CVResult] = {}

    progress = st.progress(0, text="Comparando métodos por validação cruzada...")
    for i, cand in enumerate(candidates, start=1):
        try:
            res = evaluate_candidate_cv(cand, xy, z, transform_mode)
            result_by_label[cand.label] = res
            rows.append(
                {
                    "método": cand.label,
                    "família": cand.method,
                    "RMSE": res.rmse,
                    "MAE": res.mae,
                    "R²": res.r2,
                    "folds": res.n_folds,
                    "status": "ok",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "método": cand.label,
                    "família": cand.method,
                    "RMSE": np.nan,
                    "MAE": np.nan,
                    "R²": np.nan,
                    "folds": np.nan,
                    "status": f"falhou: {exc}",
                }
            )
        progress.progress(i / len(candidates), text=f"Testando {i}/{len(candidates)} métodos...")
    progress.empty()

    metrics = pd.DataFrame(rows)
    valid = metrics.dropna(subset=["RMSE"]).sort_values("RMSE", ascending=True)
    if valid.empty:
        raise RuntimeError("Nenhum método conseguiu rodar. Verifique dados, CRS e instalação das bibliotecas.")

    best_label = valid.iloc[0]["método"]
    best_candidate = next(c for c in candidates if c.label == best_label)
    return metrics.sort_values("RMSE", ascending=True, na_position="last"), best_candidate


# -----------------------------
# Grade, mapa e exportação
# -----------------------------
def create_prediction_grid(area_gdf: gpd.GeoDataFrame, resolution: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xmin, ymin, xmax, ymax = area_gdf.total_bounds
    xs = np.arange(xmin, xmax + resolution, resolution)
    ys = np.arange(ymin, ymax + resolution, resolution)
    xx, yy = np.meshgrid(xs, ys)
    flat_xy = np.column_stack([xx.ravel(), yy.ravel()])

    area_union = geometry_union(area_gdf)

    try:
        import shapely
        mask_flat = shapely.contains_xy(area_union, flat_xy[:, 0], flat_xy[:, 1])
    except Exception:
        prepared = prep(area_union)
        mask_flat = np.array([prepared.contains(Point(x, y)) or prepared.touches(Point(x, y)) for x, y in flat_xy])

    return xs, ys, xx, yy, mask_flat


def interpolate_grid(
    best_candidate: Candidate,
    xy: np.ndarray,
    z_original: np.ndarray,
    transform_mode: str,
    flat_xy: np.ndarray,
    mask_flat: np.ndarray,
    grid_shape: Tuple[int, int],
) -> np.ndarray:
    z_model = transform_values(z_original, transform_mode)
    valid_xy = flat_xy[mask_flat]
    pred_model = predict_candidate(best_candidate, xy, z_model, valid_xy)
    pred_original = inverse_transform_values(pred_model, transform_mode)

    z_grid = np.full(flat_xy.shape[0], np.nan, dtype=float)
    z_grid[mask_flat] = pred_original
    return z_grid.reshape(grid_shape)


def make_map_figure(
    area_gdf: gpd.GeoDataFrame,
    points_gdf: gpd.GeoDataFrame,
    value_col: str,
    xs: np.ndarray,
    ys: np.ndarray,
    z_grid: np.ndarray,
    title: str,
):
    fig, ax = plt.subplots(figsize=(10, 8))
    extent = [xs.min(), xs.max(), ys.min(), ys.max()]
    im = ax.imshow(
        z_grid,
        extent=extent,
        origin="lower",
        interpolation="nearest",
        aspect="equal",
    )
    area_gdf.boundary.plot(ax=ax, linewidth=1.5)
    points_gdf.plot(ax=ax, markersize=20)
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(value_col)
    ax.grid(True, alpha=0.25)
    return fig


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def geotiff_bytes(
    xs: np.ndarray,
    ys: np.ndarray,
    z_grid: np.ndarray,
    crs: Any,
    resolution: float,
) -> bytes:
    if not RASTERIO_AVAILABLE:
        raise RuntimeError("Rasterio não está instalado. Instale com: pip install rasterio")

    nodata = -9999.0
    arr = np.where(np.isnan(z_grid), nodata, z_grid).astype("float32")

    # Rasterio escreve a primeira linha como norte/topo; ys está crescente, então inverte verticalmente.
    arr_to_write = np.flipud(arr)
    transform = from_origin(xs.min(), ys.max(), resolution, resolution)

    memfile = io.BytesIO()
    with rasterio.io.MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            height=arr_to_write.shape[0],
            width=arr_to_write.shape[1],
            count=1,
            dtype="float32",
            crs=crs,
            transform=transform,
            nodata=nodata,
        ) as dataset:
            dataset.write(arr_to_write, 1)
        memfile.write(mem.read())
    memfile.seek(0)
    return memfile.getvalue()


# -----------------------------
# Interface lateral
# -----------------------------
st.sidebar.header("1) Dados de entrada")
area_zip = st.sidebar.file_uploader("Shapefile do talhão (.zip)", type=["zip"])
coord_excel = st.sidebar.file_uploader("Excel com coordenadas e/ou análise de solo", type=["xlsx", "xls"])
soil_excel = st.sidebar.file_uploader("Excel de análise de solo separado (opcional)", type=["xlsx", "xls"])

st.sidebar.header("2) Parâmetros")
area_epsg_if_missing = st.sidebar.number_input(
    "EPSG do shapefile se ele não tiver CRS",
    min_value=1,
    max_value=999999,
    value=31982,
    step=1,
    help="Ex.: SIRGAS 2000 / UTM 22S = EPSG:31982; UTM 23S = EPSG:31983; WGS84 latitude/longitude = EPSG:4326.",
)
points_epsg = st.sidebar.number_input(
    "EPSG das coordenadas do Excel",
    min_value=1,
    max_value=999999,
    value=31982,
    step=1,
)
resolution = st.sidebar.number_input(
    "Resolução do grid/interpolação em metros",
    min_value=1.0,
    max_value=1000.0,
    value=20.0,
    step=5.0,
)
outlier_method = st.sidebar.selectbox(
    "Tratamento de outliers",
    ["MAD robusto", "IQR", "Z-score clássico", "Não remover"],
    index=0,
)
transform_mode_ui = st.sidebar.selectbox(
    "Transformação dos dados antes do modelo",
    ["Nenhuma", "log1p"],
    index=0,
    help="log1p pode ajudar atributos muito assimétricos, como P, K, micronutrientes ou MO em algumas bases.",
)
transform_mode = "log1p" if transform_mode_ui == "log1p" else "none"
clip_inside = st.sidebar.checkbox("Manter apenas pontos dentro do talhão", value=True)
include_kriging = st.sidebar.checkbox("Testar krigagem ordinária", value=True, disabled=not PYKRIGE_AVAILABLE)

if not PYKRIGE_AVAILABLE:
    st.sidebar.warning("PyKrige não encontrado. A krigagem será desativada até instalar pykrige.")

if area_zip is None or coord_excel is None:
    st.info("Envie o shapefile do talhão em .zip e o Excel com coordenadas/análise de solo para começar.")
    st.stop()

# -----------------------------
# Pipeline principal
# -----------------------------
try:
    area_raw = read_shapefile_zip(area_zip)
    df_coord = clean_column_names(read_excel_first_sheet(coord_excel))

    if soil_excel is not None:
        df_soil = clean_column_names(read_excel_first_sheet(soil_excel))
        common_cols = sorted(list(set(df_coord.columns).intersection(set(df_soil.columns))))
        if not common_cols:
            st.error("Não encontrei coluna comum entre Excel de coordenadas e Excel de análise para fazer a união.")
            st.stop()
        join_col = st.selectbox("Coluna comum para unir coordenadas e análise de solo", common_cols)
        df = df_coord.merge(df_soil, on=join_col, how="inner")
        st.success(f"Arquivos unidos por '{join_col}'. Linhas após união: {len(df)}")
    else:
        df = df_coord.copy()

    if df.empty:
        st.error("O Excel ficou vazio após leitura/união.")
        st.stop()

    numeric_candidates = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().sum() > 0]

    st.subheader("Configuração das colunas")
    c1, c2, c3 = st.columns(3)
    with c1:
        x_col = st.selectbox("Coluna X / Longitude / Este", numeric_candidates)
    with c2:
        y_col = st.selectbox("Coluna Y / Latitude / Norte", numeric_candidates, index=min(1, len(numeric_candidates)-1))
    with c3:
        value_col = st.selectbox(
            "Atributo de solo para interpolar",
            [c for c in numeric_candidates if c not in [x_col, y_col]] or numeric_candidates,
        )

    run_button = st.button("Rodar análise geoestatística", type="primary")
    if not run_button:
        st.stop()

    points_raw = build_points_gdf(df, x_col, y_col, int(points_epsg))
    area, points, working_crs = prepare_crs(area_raw, points_raw, int(area_epsg_if_missing))

    if clip_inside:
        points = clip_points_to_area(points, area)

    if points.empty:
        st.error("Nenhum ponto ficou dentro do talhão. Verifique EPSG, colunas X/Y e geometria do shapefile.")
        st.stop()

    points["__x__"] = points.geometry.x
    points["__y__"] = points.geometry.y

    cleaned, removed, outlier_rule = remove_outliers(points, value_col, outlier_method)

    if len(cleaned) < 5:
        st.error("Após limpeza, sobraram menos de 5 pontos. Não é seguro interpolar/validar.")
        st.stop()

    # Agrega duplicatas exatas de coordenada para evitar singularidade em RBF/krigagem.
    model_df = aggregate_duplicate_coordinates(cleaned, "__x__", "__y__", value_col)
    if len(model_df) < 5:
        st.error("Após agrupar coordenadas duplicadas, sobraram menos de 5 pontos únicos.")
        st.stop()

    xy = model_df[["__x__", "__y__"]].to_numpy(dtype=float)
    z = model_df[value_col].to_numpy(dtype=float)

    if len(model_df) < 20:
        st.warning(
            "Atenção: há menos de 20 pontos únicos. O mapa pode ser útil como aproximação, "
            "mas a confiabilidade geoestatística fica limitada."
        )

    st.subheader("Resumo da limpeza")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pontos originais", len(points))
    m2.metric("Pontos usados", len(cleaned))
    m3.metric("Outliers removidos", len(removed))
    m4.metric("Pontos únicos", len(model_df))
    st.write(outlier_rule)

    with st.expander("Ver pontos removidos como outliers"):
        if removed.empty:
            st.write("Nenhum ponto removido.")
        else:
            st.dataframe(removed.drop(columns="geometry", errors="ignore"), use_container_width=True)

    st.subheader("Seleção automática do melhor método")
    metrics, best = run_model_selection(xy, z, transform_mode, include_kriging)
    st.dataframe(metrics, use_container_width=True)
    st.success(f"Melhor método pelo menor RMSE: {best.label}")

    st.subheader("Mapa interpolado")
    xs, ys, xx, yy, mask_flat = create_prediction_grid(area, float(resolution))
    flat_xy = np.column_stack([xx.ravel(), yy.ravel()])
    z_grid = interpolate_grid(best, xy, z, transform_mode, flat_xy, mask_flat, xx.shape)

    # Para plotar pontos limpos como GeoDataFrame
    cleaned_plot = cleaned.copy()
    fig = make_map_figure(
        area,
        cleaned_plot,
        value_col,
        xs,
        ys,
        z_grid,
        title=f"{value_col} | {best.label}",
    )
    st.pyplot(fig, clear_figure=True)

    st.subheader("Exportações")
    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "Baixar pontos limpos (.csv)",
            data=dataframe_to_csv_bytes(cleaned.drop(columns="geometry", errors="ignore")),
            file_name=f"pontos_limpos_{value_col}.csv",
            mime="text/csv",
        )
    with e2:
        st.download_button(
            "Baixar ranking dos métodos (.csv)",
            data=dataframe_to_csv_bytes(metrics),
            file_name=f"ranking_metodos_{value_col}.csv",
            mime="text/csv",
        )
    with e3:
        if RASTERIO_AVAILABLE:
            tif = geotiff_bytes(xs, ys, z_grid, area.crs, float(resolution))
            st.download_button(
                "Baixar mapa interpolado (.tif)",
                data=tif,
                file_name=f"mapa_interpolado_{value_col}.tif",
                mime="image/tiff",
            )
        else:
            st.warning("Instale rasterio para exportar GeoTIFF.")

    with st.expander("Diagnóstico técnico"):
        st.write({
            "CRS de trabalho": working_crs,
            "Método vencedor": best.label,
            "Parâmetros": best.params,
            "Resolução do grid_m": resolution,
            "Transformação": transform_mode_ui,
            "Tratamento de outliers": outlier_method,
        })

except Exception as exc:
    st.error(f"Erro na análise: {exc}")
    st.stop()
