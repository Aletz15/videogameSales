# =============================================================================
# Dashboard de Ventas de Videojuegos + Modelo de predicción de Global_Sales
# =============================================================================
#   Estima las ventas globales TÍPICAS (mediana, en millones de copias) de un
#   juego a partir de su Plataforma, Año, Género y Publisher, y da un RANGO.
#   Además pronostica la tendencia de ventas para los próximos años.
# =============================================================================
import datetime
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, train_test_split

st.set_page_config(page_title="Dashboard de Ventas de Videojuegos", page_icon="🎮", layout="wide")

# --- CONSTANTES --------------------------------------------------------------
COLUMNAS_BASE = ["Platform", "Year", "Genre", "Publisher", "Global_Sales"]
REGIONES = {"NA_Sales": "Norteamérica", "EU_Sales": "Europa", "JP_Sales": "Japón", "Other_Sales": "Otras regiones"}
SEMILLA = 42
SUAVIZADO = 10          # fuerza del suavizado del promedio por publisher
MIN_JUEGOS_PLATAFORMA = 30

# Pronóstico a futuro
ANIOS_FUTURO = 5          # años a pronosticar por defecto
VENTANA_TENDENCIA = 8     # años completos más recientes usados para la tendencia
ANIO_ACTUAL = max(datetime.date.today().year, 2026)     # "hoy"
ANIO_MAX_SIM = max(2030, ANIO_ACTUAL + 4)               # se pronostica hasta 2030 (o 4 años adelante)
ANIOS_DESTACADOS = list(range(ANIO_ACTUAL, ANIO_MAX_SIM + 1))   # 2026–2030
Z80 = 1.2816              # z para un intervalo del 80 %

NOMBRES_VARS = {
    "Year": "Año de lanzamiento",
    "Platform_Code": "Plataforma",
    "Genre_Code": "Género",
    "Publisher_Enc": "Historial de ventas del publisher",
    "Publisher_Games": "Experiencia del publisher (nº de juegos)",
    "Platform_Games": "Tamaño de la plataforma (nº de juegos)",
    "Genre_Games": "Tamaño del género (nº de juegos)",
    "Platform_Age": "Edad de la plataforma al lanzar el juego",
}

# Casos de uso (editables). Si algún valor no existe en tus datos, la app lo avisa.
CASO_1 = dict(plataforma="PS3", anio=2010, genero="Sports", publisher="Electronic Arts")
CASO_2 = dict(anio=2011, genero="Action", publisher="Ubisoft", plataformas=["X360", "PS3", "Wii", "PC", "DS"])
CASO_3 = dict(anio=2012, publisher="Activision")
MIN_JUEGOS_COMBINACION = 10   # solo se estiman combinaciones plataforma + género con al menos estos juegos en el dataset


# =============================================================================
# 1. CARGA Y LIMPIEZA
# =============================================================================
@st.cache_data
def cargar_datos():
    candidatos = ["vgsales_gameSales2_clean.csv", "gamesSales2_azure_clean.csv", "videojuegos_limpio.csv"]
    url_github = "https://raw.githubusercontent.com/Aletz15/videogameSales/main/vgsales_gameSales2_clean.csv"

    df, fuente = None, None
    for ruta in candidatos:
        if os.path.exists(ruta):
            df, fuente = pd.read_csv(ruta), ruta
            break
    if df is None:
        df, fuente = pd.read_csv(url_github), "GitHub: vgsales_gameSales2_clean.csv"

    faltantes = [c for c in COLUMNAS_BASE if c not in df.columns]
    if faltantes:
        raise ValueError(f"Al archivo '{fuente}' le faltan las columnas: {faltantes}")

    df = df.drop_duplicates()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df = df.dropna(subset=["Year"])
    df["Year"] = df["Year"].astype(int)
    df["Publisher"] = df["Publisher"].fillna("Unknown")
    df["Global_Sales"] = pd.to_numeric(df["Global_Sales"], errors="coerce")
    df = df[df["Global_Sales"] > 0].reset_index(drop=True)
    if "Name" not in df.columns:
        df["Name"] = [f"Juego #{i + 1}" for i in range(len(df))]
    return df, fuente


# =============================================================================
# 2. MODELO
#    - Se separa 80 % entrenamiento / 20 % prueba ANTES de crear variables.
#    - El historial del publisher se calcula solo con datos de entrenamiento
#      (validación cruzada interna + suavizado) para evitar fuga de información.
#    - Tres modelos Gradient Boosting de cuantiles: 10 %, 50 % (mediana) y 90 %.
# =============================================================================
def _suavizar(objetivo, grupos, m=SUAVIZADO):
    """Promedio por grupo 'jalado' hacia el promedio global (útil con pocos juegos)."""
    g = objetivo.mean()
    s = objetivo.groupby(grupos).agg(["sum", "count"])
    return ((s["sum"] + g * m) / (s["count"] + m)).to_dict(), g


def _construir_X(d, maps, pub_enc):
    X = pd.DataFrame(index=d.index)
    X["Year"] = d["Year"].astype(float)
    X["Platform_Code"] = d["Platform"].map(maps["plat_code"]).fillna(-1)
    X["Genre_Code"] = d["Genre"].map(maps["gen_code"]).fillna(-1)
    X["Publisher_Enc"] = pub_enc
    X["Publisher_Games"] = d["Publisher"].map(maps["pub_n"]).fillna(0)
    X["Platform_Games"] = d["Platform"].map(maps["plat_n"]).fillna(0)
    X["Genre_Games"] = d["Genre"].map(maps["gen_n"]).fillna(0)
    X["Platform_Age"] = (d["Year"] - d["Platform"].map(maps["plat_first"])).fillna(0)
    return X


def _intervalo(art, X):
    lo = np.expm1(art["modelos"][0.1].predict(X))
    me = np.expm1(art["modelos"][0.5].predict(X))
    hi = np.expm1(art["modelos"][0.9].predict(X))
    lo, me, hi = (np.clip(v, 0, None) for v in (lo, me, hi))
    return np.minimum(lo, me), me, np.maximum(hi, me)


@st.cache_resource(show_spinner="Entrenando el modelo (solo la primera vez)...")
def entrenar_modelo():
    d, _ = cargar_datos()
    y = d["Global_Sales"]

    idx_tr, idx_te = train_test_split(d.index, test_size=0.2, random_state=SEMILLA)
    tr, te = d.loc[idx_tr], d.loc[idx_te]
    y_tr, y_te = y.loc[idx_tr], y.loc[idx_te]
    ylog_tr = np.log1p(y_tr)

    maps = {
        "plat_code": {p: i for i, p in enumerate(sorted(tr["Platform"].unique()))},
        "gen_code": {p: i for i, p in enumerate(sorted(tr["Genre"].unique()))},
        "pub_n": tr["Publisher"].value_counts().to_dict(),
        "plat_n": tr["Platform"].value_counts().to_dict(),
        "gen_n": tr["Genre"].value_counts().to_dict(),
        # percentil 2 y no el mínimo: hay años atípicos en algunas plataformas
        "plat_first": tr.groupby("Platform")["Year"].quantile(0.02).to_dict(),
    }
    pub_map, g = _suavizar(ylog_tr, tr["Publisher"])
    maps["pub_enc"], maps["global_log"] = pub_map, g

    # Historial del publisher para las filas de entrenamiento (validación cruzada interna)
    oof = np.zeros(len(tr))
    for a, b in KFold(5, shuffle=True, random_state=SEMILLA).split(np.arange(len(tr))):
        m_, g_ = _suavizar(ylog_tr.iloc[a], tr["Publisher"].iloc[a])
        oof[b] = tr["Publisher"].iloc[b].map(m_).fillna(g_).values

    X_tr = _construir_X(tr, maps, oof)
    X_te = _construir_X(te, maps, te["Publisher"].map(pub_map).fillna(g).values)

    def gb(alpha):
        return GradientBoostingRegressor(
            loss="quantile", alpha=alpha, n_estimators=200, learning_rate=0.05,
            max_depth=3, min_samples_leaf=20, subsample=0.8, random_state=SEMILLA,
        )

    modelos = {q: gb(q).fit(X_tr, ylog_tr) for q in (0.1, 0.5, 0.9)}
    art = {"modelos": modelos, "maps": maps}

    lo, me, hi = _intervalo(art, X_te)
    mediana_train = float(y_tr.median())
    base = np.full(len(y_te), mediana_train)
    art["metricas"] = {
        "mae_modelo": mean_absolute_error(y_te, me),
        "mae_base": mean_absolute_error(y_te, base),
        "spearman": float(pd.Series(me, index=y_te.index).corr(y_te, method="spearman")),
        "cobertura": float(np.mean((y_te >= lo) & (y_te <= hi))),
        "mediana_train": mediana_train,
        "n_train": len(tr), "n_test": len(te),
    }
    art["test"] = te.assign(Real=y_te, Pred=me, Lo=lo, Hi=hi)
    art["idx_test"] = set(idx_te)

    imp = permutation_importance(
        modelos[0.5], X_te, np.log1p(y_te), scoring="neg_mean_absolute_error",
        n_repeats=5, random_state=SEMILLA,
    )
    vals = np.clip(imp.importances_mean, 0, None)
    pct = vals / vals.sum() * 100 if vals.sum() > 0 else vals
    art["importancia"] = (
        pd.DataFrame({"Variable": [NOMBRES_VARS[c] for c in X_te.columns], "Peso relativo (%)": pct})
        .sort_values("Peso relativo (%)", ascending=True)
    )

    # Años en los que cada plataforma realmente tiene juegos (percentil 1 a 99)
    q = d.groupby("Platform")["Year"].quantile([0.01, 0.99]).unstack()
    art["rango_plat"] = {p: (int(np.floor(r[0.01])), int(np.ceil(r[0.99]))) for p, r in q.iterrows()}
    art["plat_total"] = d["Platform"].value_counts().to_dict()
    return art


def predecir_lote(art, d):
    d = d.reset_index(drop=True)
    pub_e = d["Publisher"].map(art["maps"]["pub_enc"]).fillna(art["maps"]["global_log"]).values
    return _intervalo(art, _construir_X(d, art["maps"], pub_e))


def predecir_juego(art, plataforma, anio, genero, publisher):
    d = pd.DataFrame({"Platform": [plataforma], "Year": [anio], "Genre": [genero], "Publisher": [publisher]})
    lo, me, hi = predecir_lote(art, d)
    return {"lo": float(lo[0]), "me": float(me[0]), "hi": float(hi[0]),
            "pub_n": art["maps"]["pub_n"].get(publisher, 0)}


# =============================================================================
# 3. UTILIDADES
# =============================================================================
def juegos_similares(df, plat, gen, pub, anio):
    """Busca juegos reales parecidos, relajando criterios hasta tener al menos 5."""
    base = df[(df["Platform"] == plat) & (df["Genre"] == gen)]
    cerca = base["Year"].between(anio - 2, anio + 2)
    niveles = [
        ("misma plataforma + género + publisher, ±2 años", base[(base["Publisher"] == pub) & cerca]),
        ("misma plataforma + género + publisher, todos los años", base[base["Publisher"] == pub]),
        ("misma plataforma + género, ±2 años", base[cerca]),
        ("misma plataforma + género, todos los años", base),
    ]
    for nombre, sub in niveles:
        if len(sub) >= 5:
            return nombre, sub
    return niveles[-1]


def plataformas_activas(art, anio):
    return sorted(
        p for p, (a, b) in art["rango_plat"].items()
        if a <= anio <= b and art["plat_total"].get(p, 0) >= MIN_JUEGOS_PLATAFORMA
    )


def filtrar_por_publisher(df, plataformas, pub, minimo=3):
    """Deja solo las plataformas donde el publisher tiene al menos `minimo` juegos en el dataset."""
    cuenta = df[df["Publisher"] == pub]["Platform"].value_counts()
    return [p for p in plataformas if cuenta.get(p, 0) >= minimo]


def indice(lista, deseado):
    return lista.index(deseado) if deseado in lista else 0


def tabla_juegos(sub, n=8):
    cols = [c for c in ["Name", "Platform", "Year", "Genre", "Publisher", "Global_Sales"] if c in sub.columns]
    return sub.sort_values("Global_Sales", ascending=False)[cols].head(n)


# --- Pronóstico a futuro -----------------------------------------------------
def ultimo_anio_completo(df, frac=0.25):
    """Último año con suficientes lanzamientos (los años finales del dataset vienen incompletos)."""
    n = df.groupby("Year").size()
    return int(n[n >= frac * n.max()].index.max())


def pronosticar(serie, horizonte=ANIOS_FUTURO, ventana=VENTANA_TENDENCIA):
    """Tendencia lineal sobre log(1 + valor) de los últimos `ventana` años, con rango 80 %."""
    s = serie.dropna().sort_index().tail(ventana)
    if len(s) < 3:
        return None
    x = s.index.values.astype(float)
    y = np.log1p(s.values.astype(float))
    b, a = np.polyfit(x, y, 1)                     # pendiente, intercepto
    resid = y - (a + b * x)
    sigma = np.sqrt((resid ** 2).sum() / (len(s) - 2))
    xm, sxx = x.mean(), ((x - x.mean()) ** 2).sum()
    fut = np.arange(int(x.max()) + 1, int(x.max()) + 1 + horizonte, dtype=float)
    yhat = a + b * fut
    se = sigma * np.sqrt(1 + 1 / len(s) + (fut - xm) ** 2 / sxx)   # crece al alejarse
    return pd.DataFrame({
        "Year": fut.astype(int),
        "Pred": np.clip(np.expm1(yhat), 0, None),
        "Lo": np.clip(np.expm1(yhat - Z80 * se), 0, None),
        "Hi": np.clip(np.expm1(yhat + Z80 * se), 0, None),
        "Cambio anual (%)": (np.exp(b) - 1) * 100,
    })


def evaluar_pronostico(serie, k=3, ventana=VENTANA_TENDENCIA):
    """Prueba hacia atrás: se ocultan los últimos k años, se pronostican y se compara con lo real."""
    s = serie.dropna().sort_index()
    if len(s) < ventana + k or (s.iloc[-k:] <= 0).any():
        return None
    train, test = s.iloc[:-k], s.iloc[-k:]
    p = pronosticar(train, k, ventana)
    if p is None:
        return None
    err_modelo = np.mean(np.abs(p["Pred"].values - test.values) / test.values) * 100
    err_naive = np.mean(np.abs(train.iloc[-1] - test.values) / test.values) * 100
    return err_modelo, err_naive, int(test.index.min()), int(test.index.max())


def tasa_anual(serie, ventana=VENTANA_TENDENCIA):
    """Cambio anual promedio (fracción) de una serie positiva, ajustando una recta a log(valor).
    Devuelve (tasa, error estándar de la pendiente) o None si hay muy pocos años."""
    s = serie[serie > 0].dropna().sort_index().tail(ventana)
    if len(s) < 4:
        return None
    x, y = s.index.values.astype(float), np.log(s.values.astype(float))
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    se_b = np.sqrt((resid ** 2).sum() / (len(s) - 2)) / np.sqrt(((x - x.mean()) ** 2).sum())
    return float(np.exp(b) - 1), float(se_b)


@st.cache_data
def tendencia_perfil(genero, ventana=VENTANA_TENDENCIA):
    """Tendencia anual de la venta MEDIANA por juego del género (o de todo el mercado si no hay datos)."""
    d, _ = cargar_datos()
    d = d[d["Year"] <= ultimo_anio_completo(d)]
    t = tasa_anual(d[d["Genre"] == genero].groupby("Year")["Global_Sales"].median(), ventana)
    if t is not None:
        return t[0], t[1], f"los juegos de {genero}"
    t = tasa_anual(d.groupby("Year")["Global_Sales"].median(), ventana)
    return (t[0], t[1], "todo el mercado") if t is not None else (0.0, 0.0, "sin tendencia disponible")


def proyectar(lo, me, hi, pasos, tasa, se_b):
    """Lleva una estimación del último año completo `pasos` años al futuro.
    La mediana se multiplica por la tendencia; el rango además se abre con la incertidumbre de la tendencia."""
    pasos = np.asarray(pasos, dtype=float)
    f = (1 + tasa) ** pasos
    ens = np.exp(Z80 * se_b * pasos)
    return lo * f / ens, me * f, hi * f * ens


# =============================================================================
# 4. EJECUCIÓN PRINCIPAL
# =============================================================================
try:
    df, FUENTE = cargar_datos()
except Exception as e:  # noqa: BLE001
    st.error(f"No se pudieron cargar los datos: {e}")
    st.stop()

art = entrenar_modelo()
M = art["metricas"]

todas_plataformas = sorted(df["Platform"].unique().tolist())
todos_generos = sorted(df["Genre"].unique().tolist())
publishers_por_frecuencia = df["Publisher"].value_counts().index.tolist()
y_min, y_max = int(df["Year"].min()), int(df["Year"].max())
ULTIMO_COMPLETO = ultimo_anio_completo(df)

# --- SIDEBAR -----------------------------------------------------------------
st.sidebar.header("Filtros")
st.sidebar.caption("Los filtros afectan a las pestañas de análisis y al pronóstico. El modelo siempre usa todos los datos.")
buscar_nombre = st.sidebar.text_input("Buscar juego por nombre", placeholder="Ej: Mario, Zelda, Call of Duty...")
rango_anios = st.sidebar.slider("Rango de años", min_value=y_min, max_value=y_max, value=(y_min, y_max))
plataformas_sel = st.sidebar.multiselect("Plataforma(s)", options=todas_plataformas, default=todas_plataformas)
generos_sel = st.sidebar.multiselect("Género(s)", options=todos_generos, default=todos_generos)
publishers_sel = st.sidebar.multiselect("Publisher(s) (opcional)", options=sorted(df["Publisher"].unique()), default=[])

metricas_disponibles = {"Ventas Globales (Global_Sales)": "Global_Sales"}
for col, nombre in REGIONES.items():
    if col in df.columns:
        metricas_disponibles[f"Ventas {nombre} ({col})"] = col
metrica_label = st.sidebar.selectbox("Métrica para las gráficas", list(metricas_disponibles.keys()), index=0)
metrica_col = metricas_disponibles[metrica_label]
min_juegos = st.sidebar.slider("Mín. de juegos para rankings", 5, 100, 30, step=5,
                               help="Evita que una plataforma o publisher con 2 juegos exitosos aparezca como 'el mejor'.")
st.sidebar.caption(f"Datos: {FUENTE}")

df_f = df[(df["Year"] >= rango_anios[0]) & (df["Year"] <= rango_anios[1])]
if plataformas_sel:
    df_f = df_f[df_f["Platform"].isin(plataformas_sel)]
if generos_sel:
    df_f = df_f[df_f["Genre"].isin(generos_sel)]
if publishers_sel:
    df_f = df_f[df_f["Publisher"].isin(publishers_sel)]
if buscar_nombre.strip():
    df_f = df_f[df_f["Name"].astype(str).str.contains(buscar_nombre.strip(), case=False, na=False, regex=False)]

# --- ENCABEZADO --------------------------------------------------------------
st.title("🎮 Dashboard de Ventas de Videojuegos")
st.caption("Ventas en millones de copias. Cada fila del dataset es un juego en una plataforma "
           "(el mismo título en PS3 y en X360 son dos filas).")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Juegos", f"{len(df_f):,}")
k2.metric("Ventas globales (M)", f"{df_f['Global_Sales'].sum():,.1f}")
k3.metric("Venta promedio por juego (M)", f"{df_f['Global_Sales'].mean():.2f}" if len(df_f) else "N/D")
k4.metric("Venta mediana por juego (M)", f"{df_f['Global_Sales'].median():.2f}" if len(df_f) else "N/D",
          help="La mediana es el juego 'típico'. Es mucho menor que el promedio porque unos pocos éxitos enormes lo inflan.")

tab_graf, tab_reg, tab_tabla, tab_mod, tab_sim, tab_fut, tab_casos = st.tabs([
    "📊 Gráficas", "🌍 Regiones", "📋 Tabla y exportación",
    "🧠 Modelo y factores", "🔮 Simulador", "🔭 Futuro", "✅ Casos de uso",
])

# =============================================================================
# PESTAÑA: GRÁFICAS
# =============================================================================
with tab_graf:
    if df_f.empty:
        st.warning("No hay registros con los filtros seleccionados.")
    else:
        d_pos = df_f[df_f[metrica_col] > 0]
        c1, c2 = st.columns(2)
        with c1:
            # Histograma calculado sobre log10(ventas) (el de Plotly con log_x sale vacío)
            if len(d_pos):
                logv = np.log10(d_pos[metrica_col].values)
                conteos, bordes = np.histogram(logv, bins=35)
                centros, ancho = (bordes[:-1] + bordes[1:]) / 2, np.diff(bordes)
                fig = go.Figure(go.Bar(
                    x=centros, y=conteos, width=ancho,
                    customdata=np.column_stack([10 ** bordes[:-1], 10 ** bordes[1:]]),
                    hovertemplate="De %{customdata[0]:.2f} a %{customdata[1]:.2f} millones de copias"
                                  "<br>%{y} juegos<extra></extra>",
                ))
                marcas = list(range(int(np.floor(logv.min())), int(np.ceil(logv.max())) + 1))
                fig.update_xaxes(tickvals=marcas, ticktext=[f"{10.0 ** t:g}" for t in marcas],
                                 title_text="Millones de copias (escala log)")
                fig.update_yaxes(title_text="Número de juegos")
                fig.update_layout(title=f"Distribución de {metrica_label} (escala logarítmica)", bargap=0.02)
                st.plotly_chart(fig)
            else:
                st.info("No hay ventas mayores a cero para graficar con estos filtros.")
            st.caption("La mayoría de los juegos vende poco y unos pocos venden muchísimo. "
                       "Por eso se usa escala logarítmica y por eso el promedio engaña.")
        with c2:
            gen_agg = (df_f.groupby("Genre")[metrica_col].mean().reset_index().sort_values(metrica_col))
            fig = px.bar(gen_agg, x=metrica_col, y="Genre", orientation="h", text_auto=".2f",
                         color=metrica_col, color_continuous_scale="teal",
                         title="Promedio por género (M)")
            st.plotly_chart(fig)

        c3, c4 = st.columns(2)
        for col_ui, campo, escala, titulo in [(c3, "Platform", "magma", "plataformas"), (c4, "Publisher", "plasma", "publishers")]:
            with col_ui:
                conteo = df_f[campo].value_counts()
                validos = conteo[conteo >= min_juegos].index
                base = df_f[df_f[campo].isin(validos)]
                if len(validos) == 0:
                    base = df_f
                    st.caption(f"Ningún {campo} llega a {min_juegos} juegos con estos filtros; se muestran todos.")
                agg = (base.groupby(campo)[metrica_col].mean().reset_index()
                       .sort_values(metrica_col, ascending=False).head(10).sort_values(metrica_col))
                fig = px.bar(agg, x=metrica_col, y=campo, orientation="h", text_auto=".2f",
                             color=metrica_col, color_continuous_scale=escala,
                             title=f"Top 10 {titulo} por promedio (mín. {min_juegos} juegos)")
                st.plotly_chart(fig)

        anual = (df_f.groupby("Year").agg(Total=(metrica_col, "sum"), Promedio=(metrica_col, "mean"),
                                           Lanzamientos=(metrica_col, "count")).reset_index().sort_values("Year"))
        c5, c6 = st.columns(2)
        with c5:
            fig = px.bar(anual, x="Year", y="Total", title="Ventas TOTALES por año de lanzamiento (M)",
                         labels={"Total": "Millones de copias", "Year": "Año"})
            st.plotly_chart(fig)
            st.caption("Esta gráfica responde '¿qué año acumuló más ventas?'. "
                       "Es descriptiva: muestra lo que pasó. Para el futuro, ve a la pestaña 🔭 Futuro.")
        with c6:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Scatter(x=anual["Year"], y=anual["Promedio"], name="Promedio por juego (M)",
                                     mode="lines+markers"), secondary_y=False)
            fig.add_trace(go.Scatter(x=anual["Year"], y=anual["Lanzamientos"], name="Nº de lanzamientos",
                                     mode="lines+markers", line=dict(dash="dash")), secondary_y=True)
            fig.update_layout(title_text="Promedio por juego vs. cantidad de lanzamientos")
            fig.update_yaxes(title_text="Promedio (M)", secondary_y=False)
            fig.update_yaxes(title_text="Lanzamientos", secondary_y=True)
            st.plotly_chart(fig)
            st.caption("Años con pocos lanzamientos pueden tener promedios muy altos o bajos solo por azar.")

# =============================================================================
# PESTAÑA: REGIONES
# =============================================================================
with tab_reg:
    st.subheader("Ventas por región")
    cols_reg = [c for c in REGIONES if c in df_f.columns]
    if df_f.empty:
        st.warning("No hay registros con los filtros seleccionados.")
    elif cols_reg:
        tot = pd.DataFrame({"Región": [REGIONES[c] for c in cols_reg],
                            "Ventas (M)": [float(df_f[c].sum()) for c in cols_reg]})
        r1, r2 = st.columns(2)
        with r1:
            st.plotly_chart(px.bar(tot, x="Región", y="Ventas (M)", text_auto=".1f", color="Región",
                                   title="Ventas acumuladas por región (M)"))
        with r2:
            g = df_f.groupby("Genre")[cols_reg].sum()
            share = (g.div(g.sum(axis=1), axis=0) * 100).reset_index().melt(
                id_vars="Genre", var_name="Col", value_name="Porcentaje")
            share["Región"] = share["Col"].map(REGIONES)
            st.plotly_chart(px.bar(share, x="Genre", y="Porcentaje", color="Región",
                                   title="¿De qué región viene la venta de cada género? (%)"))
        st.dataframe(tot.round(2), hide_index=True)
    else:
        st.info("El archivo cargado no trae ventas por región (NA, EU, JP, Other); se muestra el total por plataforma.")
        top = df_f.groupby("Platform")["Global_Sales"].sum().reset_index().sort_values("Global_Sales", ascending=False).head(12)
        st.plotly_chart(px.bar(top, x="Platform", y="Global_Sales", text_auto=".1f",
                               title="Ventas globales acumuladas por plataforma (Top 12)"))

# =============================================================================
# PESTAÑA: TABLA
# =============================================================================
with tab_tabla:
    st.subheader(f"Detalle de videojuegos ({len(df_f):,} registros)")
    st.download_button("⬇️ Descargar datos filtrados (CSV)", df_f.to_csv(index=False).encode("utf-8"),
                       file_name="videojuegos_filtrados.csv", mime="text/csv")
    st.dataframe(df_f, hide_index=True)

# =============================================================================
# PESTAÑA: MODELO Y FACTORES
# =============================================================================
with tab_mod:
    st.subheader("¿Qué predice el modelo y qué tan bien lo hace?")
    st.markdown(
        "**Entradas:** plataforma, año de lanzamiento, género y publisher.  \n"
        "**Salida:** ventas globales *típicas* (mediana) en millones de copias, más un rango probable (80 %).  \n"
        "El modelo se evaluó con "
        f"**{M['n_test']:,} juegos que nunca vio** (20 % reservado) y se compara contra un baseline muy simple: "
        f"decir siempre 'este juego venderá {M['mediana_train']:.2f} M' (la mediana de todos los juegos)."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Error medio (MAE) del modelo", f"{M['mae_modelo']:.3f} M",
              delta=f"{M['mae_modelo'] - M['mae_base']:+.3f} M vs baseline", delta_color="inverse",
              help="En promedio, cuántos millones de copias se equivoca. Menor es mejor.")
    m2.metric("¿Ordena bien los juegos? (Spearman)", f"{M['spearman']:.2f}",
              help="Mide si el modelo ordena los juegos de menos a más vendido. 1 = orden perfecto, 0 = al azar. "
                   "El baseline (siempre la mediana) no ordena nada: 0.")
    m3.metric("Cobertura del rango 80 %", f"{M['cobertura'] * 100:.0f} %",
              help="Porcentaje de juegos reales de la prueba que cayeron dentro del rango. Ideal: cerca de 80 %.")

    mejora = (1 - M["mae_modelo"] / M["mae_base"]) * 100
    if M["mae_modelo"] < M["mae_base"]:
        st.success(f"El modelo reduce el error en {mejora:.1f} % frente a predecir siempre la mediana.")
    else:
        st.warning("El modelo NO supera al baseline en error medio. Úsalo solo para comparar perfiles, "
                   "no para estimar cifras.")
    st.info("Lectura honesta: plataforma, año, género y publisher explican solo una parte pequeña de las ventas. "
            "Calidad del juego, marketing y franquicia no están en los datos, por eso el modelo sirve para "
            "**estimar un nivel típico y comparar perfiles**, no para anticipar éxitos individuales.")

    p1, p2 = st.columns(2)
    with p1:
        t = art["test"]
        t = t.sample(min(3000, len(t)), random_state=1)
        fig = px.scatter(t, x="Real", y="Pred", log_x=True, log_y=True, opacity=0.35,
                         hover_data=[c for c in ["Name", "Platform", "Year"] if c in t.columns],
                         title="Real vs. predicho (juegos no vistos, escala log)",
                         labels={"Real": "Ventas reales (M)", "Pred": "Ventas estimadas (M)"})
        lim = [float(min(t["Real"].min(), t["Pred"].min())), float(max(t["Real"].max(), t["Pred"].max()))]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Predicción perfecta", line=dict(dash="dash")))
        st.plotly_chart(fig)
        st.caption("Los éxitos grandes quedan por debajo de la línea: el modelo no anticipa los blockbusters.")
    with p2:
        fig = px.bar(art["importancia"], x="Peso relativo (%)", y="Variable", orientation="h",
                     text_auto=".1f", title="¿Qué factores pesan más? (importancia por permutación)")
        st.plotly_chart(fig)
        st.caption("Mide cuánto empeora el error al desordenar cada variable en juegos no vistos. "
                   "Año y edad de la plataforma están relacionados, así que comparten peso.")

    with st.expander("Cómo se construyó (para la presentación)"):
        st.markdown(
            "- **División 80/20** antes de crear variables, para no filtrar información del conjunto de prueba.\n"
            "- **Historial del publisher**: promedio de ventas (escala log) calculado solo con datos de entrenamiento, "
            "con validación cruzada interna y suavizado para publishers con pocos juegos.\n"
            "- **Variables**: año, plataforma, género, historial del publisher, nº de juegos del publisher/plataforma/género "
            "y edad de la plataforma al lanzar el juego.\n"
            "- **Modelo**: tres Gradient Boosting de cuantiles (10 %, 50 %, 90 %) con `max_depth=3` y "
            "`min_samples_leaf=20` para que no memorice juegos individuales.\n"
            "- **Por qué la mediana y un rango**: las ventas están muy sesgadas; el promedio lo dominan unos pocos éxitos.\n"
            f"- **Años futuros**: los árboles no extrapolan el año. En el simulador, para años después de "
            f"{ULTIMO_COMPLETO} se estima el perfil en {ULTIMO_COMPLETO} y se multiplica por la tendencia anual "
            "de la venta mediana del género. La tendencia del mercado completo está en la pestaña 🔭 Futuro."
        )

# =============================================================================
# PESTAÑA: SIMULADOR
#   Para años futuros: el modelo estima el perfil en el último año completo y
#   después se aplica la tendencia anual de la venta mediana del género.
# =============================================================================
with tab_sim:
    st.subheader("Simulador de ventas globales (`Global_Sales`)")
    st.write("Elige un perfil de juego. El modelo estima sus ventas **típicas** y un rango probable, "
             "y lo compara con juegos parecidos de tu dataset. También puedes elegir **años futuros**.")

    ci, co = st.columns([1, 1.5])
    with ci:
        plat = st.selectbox("Plataforma (`Platform`)", todas_plataformas, index=indice(todas_plataformas, "PS3"), key="sim_plat")
        gen = st.selectbox("Género (`Genre`)", todos_generos, index=indice(todos_generos, "Action"), key="sim_gen")
        pub = st.selectbox("Publisher (`Publisher`)", publishers_por_frecuencia,
                           index=indice(publishers_por_frecuencia, "Electronic Arts"), key="sim_pub",
                           help="Ordenados de mayor a menor número de juegos en el dataset.")
        anio_max_sim = max(ANIO_MAX_SIM, y_max)
        anio = st.slider("Año de lanzamiento (`Year`)", y_min, anio_max_sim,
                         value=min(max(2010, y_min), ULTIMO_COMPLETO), key="sim_anio",
                         help=f"Los años después de {ULTIMO_COMPLETO} son futuros: se proyectan con la tendencia.")

    es_futuro = anio > ULTIMO_COMPLETO
    anio_modelo = min(anio, ULTIMO_COMPLETO)          # el modelo de árboles no extrapola el año
    pasos = max(0, anio - ULTIMO_COMPLETO)
    tasa, se_b, fuente_tend = tendencia_perfil(gen)
    factor = (1 + tasa) ** pasos

    res = predecir_juego(art, plat, anio_modelo, gen, pub)
    base_ult = res["me"]
    res["lo"], res["me"], res["hi"] = proyectar(res["lo"], res["me"], res["hi"], pasos, tasa, se_b)
    a_p, b_p = art["rango_plat"].get(plat, (y_min, y_max))

    with co:
        r1, r2 = st.columns(2)
        r1.metric("Ventas típicas proyectadas" if es_futuro else "Ventas típicas estimadas", f"{res['me']:.2f} M",
                  delta=f"{res['me'] - M['mediana_train']:+.2f} M vs juego mediano ({M['mediana_train']:.2f} M)")
        r2.metric("Rango probable (80 %)", f"{res['lo']:.2f} – {res['hi']:.2f} M")
        st.caption("Cómo leerlo: juegos con este perfil suelen vender cerca de la estimación, pero el rango es amplio "
                   f"porque el modelo no conoce la calidad ni el marketing. En juegos no vistos, el rango acertó "
                   f"{M['cobertura'] * 100:.0f} % de las veces.")
        if es_futuro:
            st.info(f"**Proyección a {anio}.** Se parte de la estimación del modelo para {ULTIMO_COMPLETO} "
                    f"(**{base_ult:.2f} M**) y se aplica la tendencia de la venta mediana de {fuente_tend} "
                    f"(**{tasa * 100:+.1f} % por año**) durante {pasos} año(s): factor ×{factor:.2f}. "
                    "Cuanto más lejos el año, menos confiable: el modelo no sabe de consolas ni juegos nuevos.")
            if b_p < ULTIMO_COMPLETO:
                st.warning(f"{plat} ya no tenía lanzamientos después de {b_p}. En {anio} probablemente "
                           "no existiría ese mercado; elige una plataforma más reciente.")
        elif not (a_p - 1 <= anio <= b_p + 1):
            st.warning(f"{plat} solo tiene juegos entre {a_p} y {b_p} en el dataset. "
                       "Esta combinación no existió en la realidad; la estimación no es confiable.")
        if res["pub_n"] < 5:
            st.warning(f"'{pub}' tiene solo {res['pub_n']} juegos en el entrenamiento; la estimación se apoya "
                       "sobre todo en el promedio general.")

        nivel, sub = juegos_similares(df, plat, gen, pub, anio_modelo)
        st.markdown(f"**Juegos parecidos en tu dataset** ({nivel}): {len(sub)} juegos")
        if es_futuro:
            st.caption("Son juegos reales de años anteriores: sirven como referencia, no como predicción.")
        if len(sub):
            q = sub["Global_Sales"].quantile([0.25, 0.5, 0.75])
            st.write(f"Mediana en el dataset: **{q[0.5]:.2f} M** · Rango típico (percentil 25–75): {q[0.25]:.2f} – {q[0.75]:.2f} M")
            st.dataframe(tabla_juegos(sub), hide_index=True)
        else:
            st.info("No hay juegos con esta combinación en el dataset.")

    # --- Proyección del perfil a futuro ---------------------------------------
    st.divider()
    st.subheader("🔭 Proyección de este perfil a futuro")
    hasta = st.slider("Proyectar hasta el año", ULTIMO_COMPLETO + 1, ANIO_MAX_SIM,
                      value=ANIO_MAX_SIM, key="sim_hasta")
    h_sim = hasta - ULTIMO_COMPLETO
    anios_hist = list(range(a_p, min(b_p, ULTIMO_COMPLETO) + 1))
    anios_fut = list(range(ULTIMO_COMPLETO + 1, hasta + 1))

    lo_b, me_b, hi_b = predecir_lote(art, pd.DataFrame(
        {"Platform": [plat], "Year": [ULTIMO_COMPLETO], "Genre": [gen], "Publisher": [pub]}))
    lo_f, me_f, hi_f = proyectar(lo_b[0], me_b[0], hi_b[0], np.arange(1, h_sim + 1), tasa, se_b)

    # --- Predicción destacada 2026–2030 ---
    st.markdown(f"#### Predicción de `Global_Sales` {ANIOS_DESTACADOS[0]}–{ANIOS_DESTACADOS[-1]} "
                f"para {gen} en {plat} por {pub}")
    pasos_d = np.array(ANIOS_DESTACADOS) - ULTIMO_COMPLETO
    lo_d, me_d, hi_d = proyectar(lo_b[0], me_b[0], hi_b[0], pasos_d, tasa, se_b)
    cols_d = st.columns(len(ANIOS_DESTACADOS))
    for c, a_, l_, m_, h_ in zip(cols_d, ANIOS_DESTACADOS, lo_d, me_d, hi_d):
        c.metric(str(a_), f"{m_:.2f} M", help=f"Rango probable (80 %): {l_:.2f} – {h_:.2f} M")
        c.caption(f"{l_:.2f} – {h_:.2f} M")
    st.caption(f"Ventas globales típicas por juego, en millones de copias. Debajo de cada cifra, el rango probable "
               f"(80 %). Son {pasos_d[0]}–{pasos_d[-1]} años después del último dato completo ({ULTIMO_COMPLETO}), "
               "así que son escenarios de \"si la tendencia sigue igual\", no cifras seguras.")
    if b_p < ULTIMO_COMPLETO:
        st.warning(f"{plat} dejó de tener lanzamientos en {b_p}: en {ANIOS_DESTACADOS[0]}–{ANIOS_DESTACADOS[-1]} "
                   "esta plataforma ya no existiría. Elige una plataforma reciente (por ejemplo PS4, XOne o PC).")

    fig = go.Figure()
    if anios_hist:
        _, me_h, _ = predecir_lote(art, pd.DataFrame(
            {"Platform": plat, "Year": anios_hist, "Genre": gen, "Publisher": pub}))
        fig.add_trace(go.Scatter(x=anios_hist, y=me_h, mode="lines+markers", name="Estimación del modelo",
                                 hovertemplate="<b>%{x}</b><br>Estimación: %{y:.2f} millones<extra></extra>"))
    real = (df[(df["Platform"] == plat) & (df["Genre"] == gen) & (df["Year"] <= ULTIMO_COMPLETO)]
            .groupby("Year")["Global_Sales"].median())
    if len(real):
        fig.add_trace(go.Scatter(x=real.index, y=real.values, mode="markers", name=f"Mediana real ({plat}, {gen})",
                                 marker=dict(symbol="x", size=8),
                                 hovertemplate="<b>%{x}</b><br>Mediana real: %{y:.2f} millones<extra></extra>"))
    if hasta >= ANIOS_DESTACADOS[0]:
        fig.add_vrect(x0=ANIOS_DESTACADOS[0] - 0.5, x1=min(ANIOS_DESTACADOS[-1], hasta) + 0.5, fillcolor="orange",
                      opacity=0.07, line_width=0, annotation_text=f"{ANIOS_DESTACADOS[0]}–{ANIOS_DESTACADOS[-1]}",
                      annotation_position="top left")
    fig.add_trace(go.Scatter(x=anios_fut, y=hi_f, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=anios_fut, y=lo_f, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(255,127,14,0.2)", name="Rango 80 % proyectado", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=anios_fut, y=me_f, mode="lines+markers", name="Proyección",
                             line=dict(dash="dash"), customdata=np.column_stack([lo_f, hi_f]),
                             hovertemplate="<b>%{x}</b><br>Proyección: %{y:.2f} millones<br>Rango probable (80 %): "
                                           "%{customdata[0]:.2f} a %{customdata[1]:.2f} millones<extra></extra>"))
    fig.add_vline(x=ULTIMO_COMPLETO + 0.5, line_dash="dot", annotation_text="Futuro")
    if es_futuro and anio <= anios_fut[-1]:
        fig.add_vline(x=anio, line_color="orange", annotation_text=f"Tu año: {anio}", annotation_position="bottom right")
    fig.update_layout(title=f"{gen} en {plat} por {pub}: pasado y proyección", yaxis_title="Ventas típicas (M)")
    fig.update_xaxes(dtick=1 if len(anios_hist) + h_sim <= 20 else 2, tickformat="d")
    st.plotly_chart(fig)

    p_c1, p_c2 = st.columns([1, 1.3])
    with p_c1:
        st.metric(f"Tendencia anual ({fuente_tend})", f"{tasa * 100:+.1f} %",
                  help=f"Cambio anual promedio de la venta mediana por juego en los últimos "
                       f"{VENTANA_TENDENCIA} años completos. Se puede ajustar en la pestaña 🔭 Futuro.")
        st.caption("La proyección = estimación del modelo en el último año completo × la tendencia, año tras año. "
                   "El rango se abre cada año porque la tendencia misma es incierta. "
                   "Las X son la mediana real de los juegos de esta plataforma y género, para comparar.")
    with p_c2:
        tabla_sim = pd.DataFrame({
            "Año": anios_fut,
            "Proyección (M)": np.round(me_f, 2),
            "Mínimo probable (M)": np.round(lo_f, 2),
            "Máximo probable (M)": np.round(hi_f, 2),
        })
        st.dataframe(tabla_sim, hide_index=True)
        st.download_button("⬇️ Descargar proyección (CSV)", tabla_sim.to_csv(index=False).encode("utf-8"),
                           file_name=f"proyeccion_{plat}_{gen}.csv", mime="text/csv", key="sim_dl")

    # --- What-If ---------------------------------------------------------------
    st.divider()
    st.subheader("📈 Escenarios What-If")
    st.caption("Se cambia una sola variable y se mantiene el resto. Muestra lo que el modelo aprendió de los datos, "
               "no una relación de causa y efecto.")
    w1, w2 = st.columns(2)
    with w1:
        activas = plataformas_activas(art, anio_modelo)
        if es_futuro:
            st.caption(f"Año futuro: se comparan las plataformas activas en {ULTIMO_COMPLETO} "
                       f"y se proyectan a {anio} con la tendencia ({tasa * 100:+.1f} % anual).")
        con_pub = filtrar_por_publisher(df, activas, pub)
        if len(con_pub) >= 2:
            activas = con_pub
            st.caption(f"Solo plataformas activas en {anio_modelo} donde {pub} tiene al menos 3 juegos en el dataset.")
        else:
            st.warning(f"{pub} casi no tiene juegos en otras plataformas del dataset. Las barras son "
                       "extrapolaciones del modelo, no escenarios que hayan ocurrido: tómalas con mucha cautela.")
        if plat not in activas and a_p <= anio_modelo <= b_p:
            activas = activas + [plat]
        if not (a_p <= anio_modelo <= b_p):
            st.info(f"{plat} no aparece porque no tenía juegos en {anio_modelo} (solo tiene entre {a_p} y {b_p}). "
                    "Mueve el año para verla.")
        if activas:
            lo_, me_, hi_ = predecir_lote(art, pd.DataFrame(
                {"Platform": activas, "Year": anio_modelo, "Genre": gen, "Publisher": pub}))
            lo_, me_, hi_ = proyectar(lo_, me_, hi_, pasos, tasa, se_b)
            fig = go.Figure(go.Bar(
                x=activas, y=me_, text=[f"{v:.2f}" for v in me_], textposition="outside",
                customdata=np.column_stack([lo_, hi_]),
                hovertemplate="<b>%{x}</b><br>Estimación: %{y:.2f} millones<br>Rango probable (80 %): %{customdata[0]:.2f} a %{customdata[1]:.2f} millones<extra></extra>",
                error_y=dict(type="data", symmetric=False, array=hi_ - me_, arrayminus=me_ - lo_)))
            fig.update_layout(title=f"Por plataforma en {anio} ({gen}, {pub})", yaxis_title="Ventas típicas (M)")
            st.plotly_chart(fig)
            st.caption("Las barras son la estimación; las líneas, el rango 80 %.")
        else:
            st.info(f"Ninguna plataforma con suficientes juegos estaba activa en {anio_modelo}.")
    with w2:
        anios = list(range(a_p, b_p + 1))
        lo_, me_, hi_ = predecir_lote(art, pd.DataFrame({"Platform": plat, "Year": anios, "Genre": gen, "Publisher": pub}))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=anios, y=hi_, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=anios, y=lo_, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(31,119,180,0.2)", name="Rango 80 %", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=anios, y=me_, mode="lines+markers", name="Estimación",
                                 customdata=np.column_stack([lo_, hi_]),
                                 hovertemplate="<b>Año %{x}</b><br>Estimación: %{y:.2f} millones<br>Rango probable (80 %): %{customdata[0]:.2f} a %{customdata[1]:.2f} millones<extra></extra>"))
        fig.update_layout(title=f"Por año, durante la vida de {plat} ({gen}, {pub})", yaxis_title="Ventas típicas (M)")
        fig.update_xaxes(dtick=1, tickformat="d")
        st.plotly_chart(fig)

# =============================================================================
# PESTAÑA: FUTURO
# =============================================================================
with tab_fut:
    st.subheader(f"🔭 Pronóstico de ventas {ANIOS_DESTACADOS[0]}–{ANIOS_DESTACADOS[-1]}")
    st.caption(f"Estamos en {ANIO_ACTUAL}. El dataset tiene datos completos solo hasta {ULTIMO_COMPLETO} "
               "(los años siguientes traen muy pocos registros), así que la tendencia se calcula con los años "
               f"completos y se extiende hasta {ANIOS_DESTACADOS[-1]}. Los años {ULTIMO_COMPLETO + 1}–{ANIO_ACTUAL - 1} "
               "también son estimados porque el dataset no los cubre. Respeta los filtros del sidebar.")
    base_f = df_f[df_f["Year"] <= ULTIMO_COMPLETO]
    if base_f.empty:
        st.warning("No hay registros con los filtros seleccionados.")
    else:
        opciones = {
            f"Ventas totales del año — {metrica_label}": "sum",
            "Número de lanzamientos": "count",
            f"Venta promedio por juego — {metrica_label}": "mean",
        }
        f1, f2, f3 = st.columns([2, 1, 1])
        tipo = f1.radio("¿Qué quieres pronosticar?", list(opciones), key="fut_tipo")
        hasta = f2.slider("Pronosticar hasta", ANIO_ACTUAL, ANIO_MAX_SIM, ANIO_MAX_SIM, key="fut_hasta")
        ventana = f3.slider("Años recientes para la tendencia", 4, 15, VENTANA_TENDENCIA, key="fut_v",
                            help="Pocos años = reacciona a lo reciente pero es inestable. Muchos = más estable.")
        serie = base_f.groupby("Year")[metrica_col].agg(opciones[tipo]).sort_index()
        ult_anio = int(serie.index.max()) if len(serie) else ULTIMO_COMPLETO
        pron = pronosticar(serie, hasta - ult_anio, ventana)

        if pron is None:
            st.info("Hay muy pocos años con datos para calcular una tendencia con estos filtros.")
        else:
            ult_real = float(serie.iloc[-1])
            if ult_anio < ULTIMO_COMPLETO:
                st.warning(f"Con estos filtros el último año con datos es {ult_anio}, así que el pronóstico "
                           f"empieza en {ult_anio + 1}.")
            dest = pron[pron["Year"] >= ANIO_ACTUAL].reset_index(drop=True)

            # --- Tarjetas: un pronóstico por año, de hoy a 2030 ---
            st.markdown(f"#### {tipo} · pronóstico {ANIO_ACTUAL}–{hasta}")
            cols_d = st.columns(len(dest))
            for c, (_, fila) in zip(cols_d, dest.iterrows()):
                c.metric(str(int(fila["Year"])), f"{fila['Pred']:,.2f}",
                         help=f"Rango probable (80 %): {fila['Lo']:,.2f} – {fila['Hi']:,.2f}")
                c.caption(f"{fila['Lo']:,.2f} – {fila['Hi']:,.2f}")
            cambio = float(pron["Cambio anual (%)"].iloc[0])
            st.caption(f"Debajo de cada cifra, el rango probable (80 %). Tendencia usada: **{cambio:+.1f} % por año** "
                       f"(últimos {min(ventana, len(serie))} años completos, hasta {ult_anio}).")

            # --- Gráfica ---
            enlace = pd.DataFrame({"Year": [ult_anio], "Pred": [ult_real], "Lo": [ult_real], "Hi": [ult_real]})
            pc = pd.concat([enlace, pron[["Year", "Pred", "Lo", "Hi"]]], ignore_index=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=serie.index, y=serie.values, mode="lines+markers", name="Histórico (dataset)"))
            fig.add_trace(go.Scatter(x=pc["Year"], y=pc["Hi"], mode="lines", line=dict(width=0),
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=pc["Year"], y=pc["Lo"], mode="lines", line=dict(width=0),
                                     fill="tonexty", fillcolor="rgba(255,127,14,0.2)", name="Rango 80 %",
                                     hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=pc["Year"], y=pc["Pred"], mode="lines+markers", name="Pronóstico",
                                     line=dict(dash="dash"),
                                     customdata=np.column_stack([pc["Lo"], pc["Hi"]]),
                                     hovertemplate="<b>%{x}</b><br>Pronóstico: %{y:,.2f}"
                                                   "<br>Rango 80 %: %{customdata[0]:,.2f} a %{customdata[1]:,.2f}"
                                                   "<extra></extra>"))
            fig.add_vrect(x0=ult_anio - min(ventana, len(serie)) + 0.5, x1=ult_anio + 0.5,
                          fillcolor="gray", opacity=0.08, line_width=0, annotation_text="Años usados")
            fig.add_vrect(x0=ANIO_ACTUAL - 0.5, x1=hasta + 0.5, fillcolor="orange", opacity=0.10, line_width=0,
                          annotation_text=f"{ANIO_ACTUAL}–{hasta}", annotation_position="top left")
            fig.add_vline(x=ANIO_ACTUAL, line_dash="dot", annotation_text=f"Hoy ({ANIO_ACTUAL})",
                          annotation_position="bottom right")
            fig.update_layout(title=f"{tipo}: histórico y pronóstico hasta {hasta}", xaxis_title="Año")
            fig.update_xaxes(dtick=2, tickformat="d")
            st.plotly_chart(fig)

            # --- Tabla 2026–2030 + descarga ---
            def _tabla(d):
                return pd.DataFrame({
                    "Año": d["Year"].astype(int),
                    "Pronóstico": d["Pred"].round(2),
                    "Mínimo probable (80 %)": d["Lo"].round(2),
                    "Máximo probable (80 %)": d["Hi"].round(2),
                })
            k1f, k2f = st.columns([1.4, 1])
            with k1f:
                st.dataframe(_tabla(dest), hide_index=True)
                st.download_button(f"⬇️ Descargar pronóstico {ANIO_ACTUAL}–{hasta} (CSV)",
                                   _tabla(dest).to_csv(index=False).encode("utf-8"),
                                   file_name=f"pronostico_{ANIO_ACTUAL}_{hasta}.csv", mime="text/csv")
            with k2f:
                p0, p1 = float(dest["Pred"].iloc[0]), float(dest["Pred"].iloc[-1])
                st.metric(f"Cambio {ANIO_ACTUAL} → {hasta}", f"{(p1 / p0 - 1) * 100:+.1f} %" if p0 > 0 else "N/D")
                st.metric(f"Último dato real ({ult_anio})", f"{ult_real:,.2f}")
            gap = pron[pron["Year"] < ANIO_ACTUAL]
            if len(gap):
                with st.expander(f"Ver también los años estimados {int(gap['Year'].min())}–{int(gap['Year'].max())} "
                                 "(sin datos en el dataset)"):
                    st.dataframe(_tabla(gap), hide_index=True)

            bt = evaluar_pronostico(serie, k=3, ventana=ventana)
            if bt:
                e_m, e_n, a0, a1 = bt
                msg = (f"**Prueba hacia atrás:** se ocultaron {a0}–{a1} y se pronosticaron con los años previos. "
                       f"Error medio de la tendencia: **{e_m:.0f} %** · error de repetir el último año: **{e_n:.0f} %**.")
                (st.success if e_m < e_n else st.warning)(msg)
            else:
                st.caption("No hay suficientes años para la prueba hacia atrás con estos filtros.")

            st.info(f"Lectura honesta: {ANIO_ACTUAL}–{hasta} está a {ANIO_ACTUAL - ult_anio}–{hasta - ult_anio} años del "
                    "último dato completo, así que es una extrapolación de la tendencia del dataset, no un pronóstico "
                    "del mercado real. El dataset no incluye PS5, Switch, ventas digitales ni juegos recientes. "
                    "Tómalo como un escenario de \"si la tendencia continúa\".")

# =============================================================================
# PESTAÑA: CASOS DE USO
# =============================================================================
with tab_casos:
    caso = st.radio("Elige el caso de uso", ["Caso 1", "Caso 2", "Caso 3"], horizontal=True)

    # ---------------- CASO 1 ----------------
    if caso == "Caso 1":
        pl1 = CASO_1["plataforma"] if CASO_1["plataforma"] in todas_plataformas else todas_plataformas[0]
        ge1 = CASO_1["genero"] if CASO_1["genero"] in todos_generos else todos_generos[0]
        pu1 = CASO_1["publisher"] if CASO_1["publisher"] in publishers_por_frecuencia else publishers_por_frecuencia[0]
        an1 = CASO_1["anio"]
        st.markdown("### Caso 1 · ¿Tiene sentido lo que estima el modelo?")
        st.markdown(f"**Pregunta:** una empresa ({pu1}) quiere lanzar un juego de **{ge1}** para **{pl1}** "
                    f"en **{an1}**. ¿Cuánto debería esperar vender?")
        r = predecir_juego(art, pl1, an1, ge1, pu1)
        nivel, sub = juegos_similares(df, pl1, ge1, pu1, an1)
        c1a, c1b, c1c = st.columns(3)
        c1a.metric("Estimación del modelo", f"{r['me']:.2f} M")
        c1b.metric("Rango probable (80 %)", f"{r['lo']:.2f} – {r['hi']:.2f} M")
        if len(sub):
            c1c.metric("Mediana de juegos parecidos en el dataset", f"{sub['Global_Sales'].median():.2f} M",
                       help=f"{len(sub)} juegos ({nivel})")
            st.caption(f"Juegos parecidos en el dataset: {len(sub)} ({nivel}).")
            st.dataframe(tabla_juegos(sub, 6), hide_index=True)
        else:
            st.info("No hay juegos parecidos en el dataset para comparar.")

    # ---------------- CASO 2 ----------------
    elif caso == "Caso 2":
        an2 = CASO_2["anio"]
        ge2 = CASO_2["genero"] if CASO_2["genero"] in todos_generos else todos_generos[0]
        pu2 = CASO_2["publisher"] if CASO_2["publisher"] in publishers_por_frecuencia else publishers_por_frecuencia[0]
        activas2 = set(plataformas_activas(art, an2))
        plats2 = [p for p in CASO_2["plataformas"] if p in todas_plataformas and p in activas2]
        plats2_pub = filtrar_por_publisher(df, plats2, pu2)
        if len(plats2_pub) >= 2:
            plats2 = plats2_pub
        st.markdown("### Caso 2 · Cambio una sola cosa: la plataforma")
        st.markdown(f"**Pregunta:** {pu2} tiene un juego de **{ge2}** para **{an2}**. "
                    "¿Le conviene sacarlo en una plataforma o en otra?")
        if plats2:
            lo2, me2, hi2 = predecir_lote(art, pd.DataFrame({"Platform": plats2, "Year": an2, "Genre": ge2, "Publisher": pu2}))
            filas = []
            for p, a, b, c in zip(plats2, lo2, me2, hi2):
                v = df[(df["Platform"] == p) & (df["Genre"] == ge2) & df["Year"].between(an2 - 1, an2 + 1)]
                vp = v[v["Publisher"] == pu2]
                filas.append({
                    "Plataforma": p, "Estimación (M)": round(b, 2), "Rango 80 % (M)": f"{a:.2f} – {c:.2f}",
                    f"Juegos de {pu2} en el dataset (n)": len(vp),
                    f"Mediana de {pu2} en el dataset (M)": round(vp["Global_Sales"].median(), 2) if len(vp) else None,
                    "Juegos del género, cualquier publisher (n)": len(v),
                    "Mediana del género en el dataset (M)": round(v["Global_Sales"].median(), 2) if len(v) else None,
                })
            fig = go.Figure(go.Bar(x=plats2, y=me2, text=[f"{v:.2f}" for v in me2], textposition="outside",
                                   customdata=np.column_stack([lo2, hi2]),
                                   hovertemplate="<b>%{x}</b><br>Estimación: %{y:.2f} millones<br>Rango probable (80 %): %{customdata[0]:.2f} a %{customdata[1]:.2f} millones<extra></extra>",
                                   error_y=dict(type="data", symmetric=False, array=hi2 - me2, arrayminus=me2 - lo2)))
            fig.update_layout(title=f"Estimación por plataforma ({ge2}, {pu2}, {an2})", yaxis_title="Ventas típicas (M)")
            st.plotly_chart(fig)
            st.caption("La barra es la estimación; la línea vertical es el rango probable (80 %).")
            st.dataframe(pd.DataFrame(filas), hide_index=True)
        else:
            st.info("Ninguna de las plataformas del caso estaba activa en ese año en tus datos. "
                    "Edita `CASO_2` al inicio de app.py.")

    # ---------------- CASO 3 ----------------
    else:
        an3 = CASO_3["anio"]
        pu3 = CASO_3["publisher"] if CASO_3["publisher"] in publishers_por_frecuencia else publishers_por_frecuencia[0]
        st.markdown("### Caso 3 · ¿Qué combinación de plataforma y género conviene más?")
        st.markdown(f"**Pregunta:** {pu3} lanzará un juego nuevo en **{an3}** y puede elegir la plataforma y el "
                    "género. ¿Qué combinación le conviene más?")
        conteo_pg = df.groupby(["Platform", "Genre"]).size()
        mediana_pg = df.groupby(["Platform", "Genre"])["Global_Sales"].median()
        plats3 = plataformas_activas(art, an3)
        plats3_pub = filtrar_por_publisher(df, plats3, pu3)
        if len(plats3_pub) >= 2:
            plats3 = plats3_pub
        combos = [(p, g) for p in plats3 for g in todos_generos
                  if conteo_pg.get((p, g), 0) >= MIN_JUEGOS_COMBINACION]
        if combos:
            grid = pd.DataFrame(combos, columns=["Platform", "Genre"])
            grid["Year"], grid["Publisher"] = an3, pu3
            lo3, me3, hi3 = predecir_lote(art, grid)
            grid["Estimación (M)"], grid["Lo"], grid["Hi"] = me3, lo3, hi3
            heat = grid.pivot(index="Platform", columns="Genre", values="Estimación (M)")
            fig = px.imshow(heat, text_auto=".2f", aspect="auto", color_continuous_scale="Blues",
                            title=f"Ventas típicas estimadas para {pu3} en {an3} (M)",
                            labels=dict(x="Género", y="Plataforma", color="Millones"))
            st.plotly_chart(fig)
            st.caption(f"Los cuadros vacíos son combinaciones con menos de {MIN_JUEGOS_COMBINACION} juegos en el "
                       "dataset: no se estiman porque habría muy poca información.")
            top = grid.sort_values("Estimación (M)", ascending=False).head(5)
            tabla = pd.DataFrame({
                "Plataforma": top["Platform"].values,
                "Género": top["Genre"].values,
                "Estimación (M)": top["Estimación (M)"].round(2).values,
                "Rango 80 % (M)": [f"{a:.2f} – {b:.2f}" for a, b in zip(top["Lo"], top["Hi"])],
                "Juegos en el dataset (plataforma + género)": [int(conteo_pg[(p, g)]) for p, g in zip(top["Platform"], top["Genre"])],
                "Mediana en el dataset (M)": [round(float(mediana_pg[(p, g)]), 2) for p, g in zip(top["Platform"], top["Genre"])],
            })
            st.markdown("**Las 5 mejores combinaciones según el modelo**")
            st.dataframe(tabla, hide_index=True)
        else:
            st.info("No hay plataformas activas con suficientes juegos en ese año. Edita `CASO_3` al inicio de app.py.")
