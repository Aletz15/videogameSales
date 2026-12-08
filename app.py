# =============================================================================
# Dashboard de Ventas de Videojuegos + Modelo de predicción de Global_Sales
# =============================================================================
# Qué hace el modelo (en una frase):
#   Estima las ventas globales TÍPICAS (mediana, en millones de copias) de un
#   juego a partir de su Plataforma, Año, Género y Publisher, y da un RANGO
#   probable (80 %). No adivina el éxito de un juego específico.
# =============================================================================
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


def indice(lista, deseado):
    return lista.index(deseado) if deseado in lista else 0


def tabla_juegos(sub, n=8):
    cols = [c for c in ["Name", "Platform", "Year", "Genre", "Publisher", "Global_Sales"] if c in sub.columns]
    return sub.sort_values("Global_Sales", ascending=False)[cols].head(n)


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

# --- SIDEBAR -----------------------------------------------------------------
st.sidebar.header("Filtros")
st.sidebar.caption("Los filtros afectan a las pestañas de análisis. El modelo siempre usa todos los datos.")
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

tab_graf, tab_reg, tab_tabla, tab_mod, tab_sim, tab_casos = st.tabs([
    "📊 Gráficas", "🌍 Regiones", "📋 Tabla y exportación",
    "🧠 Modelo y factores", "🔮 Simulador", "✅ Casos de uso",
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
            fig = px.histogram(d_pos, x=metrica_col, nbins=35, log_x=True,
                               title=f"Distribución de {metrica_label} (escala logarítmica)",
                               labels={metrica_col: "Millones de copias (escala log)"})
            st.plotly_chart(fig)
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
                       "Es descriptiva: muestra lo que pasó, no predice nada.")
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
            "- **Por qué la mediana y un rango**: las ventas están muy sesgadas; el promedio lo dominan unos pocos éxitos."
        )

# =============================================================================
# PESTAÑA: SIMULADOR
# =============================================================================
with tab_sim:
    st.subheader("Simulador de ventas globales (`Global_Sales`)")
    st.write("Elige un perfil de juego. El modelo estima sus ventas **típicas** y un rango probable, "
             "y lo compara con juegos parecidos de tu dataset.")

    ci, co = st.columns([1, 1.5])
    with ci:
        plat = st.selectbox("Plataforma (`Platform`)", todas_plataformas, index=indice(todas_plataformas, "PS3"), key="sim_plat")
        gen = st.selectbox("Género (`Genre`)", todos_generos, index=indice(todos_generos, "Action"), key="sim_gen")
        pub = st.selectbox("Publisher (`Publisher`)", publishers_por_frecuencia,
                           index=indice(publishers_por_frecuencia, "Electronic Arts"), key="sim_pub",
                           help="Ordenados de mayor a menor número de juegos en el dataset.")
        anio = st.slider("Año de lanzamiento (`Year`)", y_min, y_max, value=min(max(2010, y_min), y_max), key="sim_anio")

    res = predecir_juego(art, plat, anio, gen, pub)
    a_p, b_p = art["rango_plat"].get(plat, (y_min, y_max))

    with co:
        r1, r2 = st.columns(2)
        r1.metric("Ventas típicas estimadas", f"{res['me']:.2f} M",
                  delta=f"{res['me'] - M['mediana_train']:+.2f} M vs juego mediano ({M['mediana_train']:.2f} M)")
        r2.metric("Rango probable (80 %)", f"{res['lo']:.2f} – {res['hi']:.2f} M")
        st.caption("Cómo leerlo: juegos con este perfil suelen vender cerca de la estimación, pero el rango es amplio "
                   f"porque el modelo no conoce la calidad ni el marketing. En juegos no vistos, el rango acertó "
                   f"{M['cobertura'] * 100:.0f} % de las veces.")
        if not (a_p - 1 <= anio <= b_p + 1):
            st.warning(f"{plat} solo tiene juegos entre {a_p} y {b_p} en el dataset. "
                       "Esta combinación no existió en la realidad; la estimación no es confiable.")
        if res["pub_n"] < 5:
            st.warning(f"'{pub}' tiene solo {res['pub_n']} juegos en el entrenamiento; la estimación se apoya "
                       "sobre todo en el promedio general.")

        nivel, sub = juegos_similares(df, plat, gen, pub, anio)
        st.markdown(f"**Juegos parecidos en tu dataset** ({nivel}): {len(sub)} juegos")
        if len(sub):
            q = sub["Global_Sales"].quantile([0.25, 0.5, 0.75])
            st.write(f"Mediana en el dataset: **{q[0.5]:.2f} M** · Rango típico (percentil 25–75): {q[0.25]:.2f} – {q[0.75]:.2f} M")
            st.dataframe(tabla_juegos(sub), hide_index=True)
        else:
            st.info("No hay juegos con esta combinación en el dataset.")

    st.divider()
    st.subheader("📈 Escenarios What-If (solo combinaciones posibles)")
    st.caption("Se cambia una sola variable y se mantiene el resto. Muestra lo que el modelo aprendió de los datos, "
               "no una relación de causa y efecto.")
    w1, w2 = st.columns(2)
    with w1:
        activas = plataformas_activas(art, anio)
        if plat not in activas and a_p <= anio <= b_p:
            activas.append(plat)
        if activas:
            lo_, me_, hi_ = predecir_lote(art, pd.DataFrame({"Platform": activas, "Year": anio, "Genre": gen, "Publisher": pub}))
            fig = go.Figure(go.Bar(
                x=activas, y=me_, text=[f"{v:.2f}" for v in me_], textposition="outside",
                error_y=dict(type="data", symmetric=False, array=hi_ - me_, arrayminus=me_ - lo_)))
            fig.update_layout(title=f"Por plataforma activa en {anio} ({gen}, {pub})", yaxis_title="Ventas típicas (M)")
            st.plotly_chart(fig)
            st.caption("Las barras son la estimación; las líneas, el rango 80 %.")
        else:
            st.info(f"Ninguna plataforma con suficientes juegos estaba activa en {anio}.")
    with w2:
        anios = list(range(a_p, b_p + 1))
        lo_, me_, hi_ = predecir_lote(art, pd.DataFrame({"Platform": plat, "Year": anios, "Genre": gen, "Publisher": pub}))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=anios, y=hi_, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=anios, y=lo_, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(31,119,180,0.2)", name="Rango 80 %"))
        fig.add_trace(go.Scatter(x=anios, y=me_, mode="lines+markers", name="Estimación"))
        fig.update_layout(title=f"Por año, durante la vida de {plat} ({gen}, {pub})", yaxis_title="Ventas típicas (M)")
        st.plotly_chart(fig)

# =============================================================================
# PESTAÑA: CASOS DE USO
# =============================================================================
with tab_casos:
    st.subheader("Tres casos de uso del modelo")
    st.info(
        "**La idea:** imagina que le preguntas a un amigo que sabe mucho de videojuegos: "
        "*'¿cuánto crees que venda un juego de este tipo?'* Tu amigo no conoce ese juego en particular; solo recuerda "
        "cómo les fue a juegos parecidos y te dice un número típico y un rango. Ese amigo es el modelo, y "
        "**todo lo que sabe viene de tu dataset limpio**. Cada caso es una forma distinta de probarlo."
    )

    # ---------------- CASO 1 ----------------
    with st.container(border=True):
        st.markdown("### Caso 1 · Le pregunto al modelo y reviso si tiene sentido")
        pl1 = CASO_1["plataforma"] if CASO_1["plataforma"] in todas_plataformas else todas_plataformas[0]
        ge1 = CASO_1["genero"] if CASO_1["genero"] in todos_generos else todos_generos[0]
        pu1 = CASO_1["publisher"] if CASO_1["publisher"] in publishers_por_frecuencia else publishers_por_frecuencia[0]
        an1 = CASO_1["anio"]
        st.markdown(f"**La pregunta:** una empresa ({pu1}) quiere lanzar un juego de **{ge1}** para **{pl1}** "
                    f"en **{an1}**. ¿Cuánto debería esperar vender?")
        st.markdown("**Qué hace la app:** el modelo da su estimación y su rango. Luego busca en tu dataset los juegos "
                    "parecidos y calcula cuánto vendieron.")
        st.markdown("**Qué buscas:** ver si lo que dice el modelo se parece a lo que pasó con juegos parecidos de tu "
                    "dataset. Es como confirmar que tu amigo no dice cosas locas.")
        r = predecir_juego(art, pl1, an1, ge1, pu1)
        nivel, sub = juegos_similares(df, pl1, ge1, pu1, an1)
        c1a, c1b, c1c = st.columns(3)
        c1a.metric("Estimación del modelo", f"{r['me']:.2f} M")
        c1b.metric("Rango probable (80 %)", f"{r['lo']:.2f} – {r['hi']:.2f} M")
        if len(sub):
            med_real = float(sub["Global_Sales"].median())
            c1c.metric("Mediana de juegos parecidos en tu dataset", f"{med_real:.2f} M",
                       help=f"{len(sub)} juegos ({nivel})")
            dentro = r["lo"] <= med_real <= r["hi"]
            st.dataframe(tabla_juegos(sub, 6), hide_index=True)
            st.markdown("**Lo que dices en la presentación:**")
            st.markdown(f"> El modelo estima unos **{r['me']:.2f} millones**. Cuando miramos los {len(sub)} juegos "
                        f"parecidos de nuestro dataset, la mediana fue **{med_real:.2f} millones**, que "
                        f"{'cae dentro' if dentro else 'queda fuera'} del rango del modelo "
                        f"({r['lo']:.2f} a {r['hi']:.2f}). "
                        f"{'Por eso la estimación es razonable.' if dentro else 'Eso nos dice que este perfil es difícil de estimar.'}")
        else:
            st.info("No hay juegos parecidos en tu dataset para comparar.")

    # ---------------- CASO 2 ----------------
    with st.container(border=True):
        st.markdown("### Caso 2 · Cambio una sola cosa y veo qué pasa")
        an2 = CASO_2["anio"]
        ge2 = CASO_2["genero"] if CASO_2["genero"] in todos_generos else todos_generos[0]
        pu2 = CASO_2["publisher"] if CASO_2["publisher"] in publishers_por_frecuencia else publishers_por_frecuencia[0]
        activas2 = set(plataformas_activas(art, an2))
        plats2 = [p for p in CASO_2["plataformas"] if p in todas_plataformas and p in activas2]
        st.markdown(f"**La pregunta:** {pu2} tiene un juego de **{ge2}** para **{an2}**. "
                    "¿Le conviene sacarlo en una plataforma o en otra?")
        st.markdown("**Qué hace la app:** le hace la misma pregunta al modelo varias veces. El juego es idéntico "
                    "(mismo género, publisher y año) y **lo único que cambia es la plataforma**.")
        st.markdown("**Qué buscas:** saber cuánto influye la plataforma por sí sola. Es como comparar el mismo carro "
                    "en varias ciudades, cambiando solo la ciudad.")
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
                                   error_y=dict(type="data", symmetric=False, array=hi2 - me2, arrayminus=me2 - lo2)))
            fig.update_layout(title=f"Estimación por plataforma ({ge2}, {pu2}, {an2})", yaxis_title="Ventas típicas (M)")
            st.plotly_chart(fig)
            st.caption("La barra es la estimación; la línea vertical es el rango probable (80 %).")
            st.dataframe(pd.DataFrame(filas), hide_index=True)
            mejor = plats2[int(np.argmax(me2))]
            st.markdown("**Lo que dices en la presentación:**")
            st.markdown(f"> Con todo lo demás igual, el modelo espera más ventas en **{mejor}**. Pero los rangos se "
                        "empalman mucho, así que la plataforma ayuda pero no decide el éxito por sí sola. "
                        "Esto muestra lo que el modelo aprendió de los datos, no que cambiar de plataforma *cause* más ventas.")
        else:
            st.info("Ninguna de las plataformas del caso estaba activa en ese año en tus datos. "
                    "Edita `CASO_2` al inicio de app.py.")

    # ---------------- CASO 3 ----------------
    with st.container(border=True):
        st.markdown("### Caso 3 · Examen sorpresa para el modelo")
        st.markdown("**La pregunta:** ¿qué tan bien le va al modelo con juegos que **nunca ha visto**?")
        st.markdown(f"**Por qué existe:** al entrenar el modelo se apartó el 20 % de tu dataset "
                    f"({M['n_test']:,} juegos) y no se le mostró. Es como estudiar con el 80 % de las preguntas y "
                    "hacer el examen con el otro 20 %: así sabes si aprendió de verdad o si se memorizó las respuestas.")
        st.markdown("**Qué hace la app:** compara lo que el modelo dijo contra lo que cada juego vendió en tu dataset, "
                    "y marca si la venta quedó dentro del rango.")
        st.markdown("**Qué buscas:** ser honesto sobre cuándo sirve el modelo y cuándo no.")
        test = art["test"]

        def tabla_ciega(t):
            out = t[["Name", "Platform", "Year", "Genre", "Publisher", "Real", "Pred", "Lo", "Hi"]].copy()
            out["¿Dentro del rango?"] = np.where((out["Real"] >= out["Lo"]) & (out["Real"] <= out["Hi"]), "Sí", "No")
            out["Rango 80 % (M)"] = out["Lo"].round(2).astype(str) + " – " + out["Hi"].round(2).astype(str)
            out = out.rename(columns={"Real": "Venta en el dataset (M)", "Pred": "Estimado por el modelo (M)"})
            out[["Venta en el dataset (M)", "Estimado por el modelo (M)"]] = \
                out[["Venta en el dataset (M)", "Estimado por el modelo (M)"]].round(2)
            return out.drop(columns=["Lo", "Hi"])

        muestra = test.sample(5, random_state=7)
        st.markdown("**3A. Cinco juegos al azar del examen** (para ver cómo le va normalmente)")
        st.dataframe(tabla_ciega(muestra), hide_index=True)
        st.caption(f"Error medio en estos 5: {mean_absolute_error(muestra['Real'], muestra['Pred']):.2f} M.")

        top = test.nlargest(5, "Real")
        st.markdown("**3B. Los 5 juegos más vendidos del examen** (aquí el modelo suele fallar)")
        st.dataframe(tabla_ciega(top), hide_index=True)
        subestima = float((top["Real"] / top["Pred"].clip(lower=0.01)).median())
        st.caption(f"En estos éxitos la venta fue, en mediana, {subestima:.0f} veces lo que estimó el modelo. "
                   "Los éxitos gigantes no se pueden anticipar solo con plataforma, año, género y publisher.")

        gta = df[df["Name"].astype(str).str.contains("Grand Theft Auto V", case=False, na=False)]
        if len(gta):
            lo_g, me_g, hi_g = predecir_lote(art, gta[["Platform", "Year", "Genre", "Publisher"]])
            tg = pd.DataFrame({
                "Juego": gta["Name"].values, "Plataforma": gta["Platform"].values,
                "Venta en el dataset (M)": gta["Global_Sales"].round(2).values,
                "Estimado por el modelo (M)": np.round(me_g, 2),
                "Rango 80 % (M)": [f"{a:.2f} – {b:.2f}" for a, b in zip(lo_g, hi_g)],
                "¿Estaba en el examen?": np.where(gta.index.isin(list(art["idx_test"])), "Sí (no lo había visto)", "No (lo vio al entrenar)"),
            })
            st.markdown("**3C. ¿Y Grand Theft Auto V?**")
            st.dataframe(tg, hide_index=True)
            st.caption("GTA V es un caso extremo: aunque el modelo lo haya visto al entrenar, no llega a cifras de "
                       "ese tamaño. Por eso no sirve como prueba de 'qué tan bien predice'.")

        st.markdown("**Lo que dices en la presentación:**")
        st.markdown(f"> En juegos que el modelo nunca vio, el rango acertó **{M['cobertura'] * 100:.0f} %** de las veces "
                    f"y el error medio fue de **{M['mae_modelo']:.2f} millones** (el baseline de siempre decir la "
                    f"mediana tuvo {M['mae_base']:.2f}). Sirve para ubicar el nivel típico de un juego, pero se queda "
                    "muy corto con los grandes éxitos. Esa es una limitación que reconozco.")

    st.success("**Frase que une todo tu proyecto:** mi modelo no adivina el éxito de un juego, "
               "estima cuánto suelen vender los juegos con ese perfil en el dataset.")
