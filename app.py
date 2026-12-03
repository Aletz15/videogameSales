import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(
    page_title="Dashboard de Ventas y Predicción de Videojuegos",
    page_icon="🎮",
    layout="wide"
)

# --- 1. CARGA Y LIMPIEZA DE DATOS ---
@st.cache_data
def cargar_datos():
    candidatos_locales = [
        "vgsales_gameSales2_clean.csv",
        "gamesSales2_azure_clean.csv",
        "videojuegos_limpio.csv",
    ]
    url_github = "https://raw.githubusercontent.com/Aletz15/videogameSales/main/vgsales_gameSales2_clean.csv"

    df = None
    for ruta in candidatos_locales:
        if os.path.exists(ruta):
            df = pd.read_csv(ruta)
            break

    if df is None:
        df = pd.read_csv(url_github)

    if "Year" in df.columns:
        df = df.dropna(subset=["Year"]).copy()
        df["Year"] = df["Year"].astype(int)
    if "Publisher" in df.columns:
        df["Publisher"] = df["Publisher"].fillna("Unknown")
    if "Name" not in df.columns:
        df["Name"] = [f"Juego #{i+1}" for i in range(len(df))]
    if "Global_Sales" in df.columns:
        df = df[df["Global_Sales"] > 0].copy()

    return df.reset_index(drop=True)


# --- 2. ENTRENAMIENTO DE MODELOS Y FEATURE ENGINEERING ---
@st.cache_resource
def entrenar_modelos(df):
    X_base = df[["Platform", "Year", "Genre", "Publisher"]]
    y_base = df["Global_Sales"]

    encoder_base = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_base_enc = encoder_base.fit_transform(X_base)

    X_train, X_test, y_train, y_test = train_test_split(
        X_base_enc, y_base, test_size=0.2, random_state=42
    )

    modelos_base = {
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=42),
    }

    resultados_base = []
    for nombre, modelo in modelos_base.items():
        modelo.fit(X_train, y_train)
        preds = modelo.predict(X_test)
        resultados_base.append({
            "Modelo": nombre,
            "MAE (Menor es mejor)": mean_absolute_error(y_test, preds),
            "R² (Mayor es mejor)": r2_score(y_test, preds),
        })
    df_resultados_base = pd.DataFrame(resultados_base)

    # Feature Engineering
    df_fe = df.copy()
    publisher_mean = df_fe.groupby("Publisher")["Global_Sales"].mean().to_dict()
    platform_freq = df_fe["Platform"].value_counts().to_dict()
    genre_freq = df_fe["Genre"].value_counts().to_dict()

    df_fe["Publisher_Sales_Mean"] = df_fe["Publisher"].map(publisher_mean)
    df_fe["Platform_Popularity"] = df_fe["Platform"].map(platform_freq)
    df_fe["Genre_Popularity"] = df_fe["Genre"].map(genre_freq)
    df_fe["Years_Since_1980"] = df_fe["Year"] - 1980

    features_fe = [
        "Platform", "Year", "Genre", "Publisher",
        "Publisher_Sales_Mean", "Platform_Popularity",
        "Genre_Popularity", "Years_Since_1980"
    ]
    X_fe = df_fe[features_fe]
    y_fe = df_fe["Global_Sales"]

    encoder_fe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    X_fe_enc = X_fe.copy()
    X_fe_enc[["Platform", "Genre", "Publisher"]] = encoder_fe.fit_transform(
        X_fe[["Platform", "Genre", "Publisher"]]
    )

    X_train_fe, X_test_fe, y_train_fe, y_test_fe = train_test_split(
        X_fe_enc, y_fe, test_size=0.2, random_state=42
    )

    gb_fe = GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=42)
    gb_fe.fit(X_train_fe, y_train_fe)
    pred_fe = gb_fe.predict(X_test_fe)

    metricas_fe = {
        "mae": mean_absolute_error(y_test_fe, pred_fe),
        "r2": r2_score(y_test_fe, pred_fe),
        "mae_orig": df_resultados_base.loc[
            df_resultados_base["Modelo"] == "Gradient Boosting", "MAE (Menor es mejor)"
        ].values[0],
        "r2_orig": df_resultados_base.loc[
            df_resultados_base["Modelo"] == "Gradient Boosting", "R² (Mayor es mejor)"
        ].values[0],
    }

    importancia_df = pd.DataFrame({
        "Variable": features_fe,
        "Importancia": gb_fe.feature_importances_
    }).sort_values(by="Importancia", ascending=True)

    return {
        "gb_fe": gb_fe,
        "encoder_fe": encoder_fe,
        "publisher_mean": publisher_mean,
        "platform_freq": platform_freq,
        "genre_freq": genre_freq,
        "global_mean": float(df["Global_Sales"].mean()),
        "df_resultados_base": df_resultados_base,
        "metricas_fe": metricas_fe,
        "importancia_df": importancia_df,
    }


def predecir_juego(plataforma, anio, genero, publisher, art):
    pub_sales = art["publisher_mean"].get(publisher, art["global_mean"])
    plat_pop = art["platform_freq"].get(plataforma, 1)
    gen_pop = art["genre_freq"].get(genero, 1)
    years_since = anio - 1980

    nuevo_juego = pd.DataFrame({
        "Platform": [plataforma],
        "Year": [anio],
        "Genre": [genero],
        "Publisher": [publisher],
        "Publisher_Sales_Mean": [pub_sales],
        "Platform_Popularity": [plat_pop],
        "Genre_Popularity": [gen_pop],
        "Years_Since_1980": [years_since],
    })

    nuevo_enc = nuevo_juego.copy()
    nuevo_enc[["Platform", "Genre", "Publisher"]] = art["encoder_fe"].transform(
        nuevo_juego[["Platform", "Genre", "Publisher"]]
    )
    prediccion = float(art["gb_fe"].predict(nuevo_enc)[0])

    return {
        "prediccion": max(0.0, prediccion),
        "pub_sales": pub_sales,
        "plat_pop": plat_pop,
        "gen_pop": gen_pop,
        "years_since": years_since,
    }


# --- EJECUCIÓN PRINCIPAL ---
df = cargar_datos()
art = entrenar_modelos(df)

# --- SIDEBAR: FILTROS ---
st.sidebar.header("Filtros")

buscar_nombre = st.sidebar.text_input(
    "Buscar juego por nombre",
    placeholder="Ej: Mario, GTA, Zelda..."
)

min_anio = int(df["Year"].min())
max_anio = int(df["Year"].max())
rango_anios = st.sidebar.slider(
    "Rango de años",
    min_value=min_anio,
    max_value=max_anio,
    value=(min_anio, max_anio)
)

todas_plataformas = sorted(df["Platform"].unique().tolist())
plataformas_sel = st.sidebar.multiselect(
    "Plataforma(s)",
    options=todas_plataformas,
    default=todas_plataformas
)

todos_generos = sorted(df["Genre"].unique().tolist())
generos_sel = st.sidebar.multiselect(
    "Género(s)",
    options=todos_generos,
    default=todos_generos
)

todos_publishers = sorted(df["Publisher"].unique().tolist())
publishers_sel = st.sidebar.multiselect(
    "Publisher(s) (opcional)",
    options=todos_publishers,
    default=[]
)

metricas_disponibles = {
    "Ventas Globales (Global_Sales)": "Global_Sales"
}
for col_reg in ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"]:
    if col_reg in df.columns:
        metricas_disponibles[col_reg] = col_reg

metrica_label = st.sidebar.selectbox(
    "Métrica principal para gráficas",
    options=list(metricas_disponibles.keys()),
    index=0
)
metrica_col = metricas_disponibles[metrica_label]

# Aplicar filtros al DataFrame
df_filtrado = df[
    (df["Year"] >= rango_anios[0]) &
    (df["Year"] <= rango_anios[1])
].copy()

if plataformas_sel:
    df_filtrado = df_filtrado[df_filtrado["Platform"].isin(plataformas_sel)]
if generos_sel:
    df_filtrado = df_filtrado[df_filtrado["Genre"].isin(generos_sel)]
if publishers_sel:
    df_filtrado = df_filtrado[df_filtrado["Publisher"].isin(publishers_sel)]
if buscar_nombre.strip():
    df_filtrado = df_filtrado[
        df_filtrado["Name"].astype(str).str.contains(buscar_nombre.strip(), case=False, na=False)
    ]

# --- ENCABEZADO Y KPIs SUPERIORES ---
st.title("🎮 Dashboard de Ventas de Videojuegos")
st.caption("Ventas expresadas en millones de copias vendidas.")

k1, k2, k3, k4 = st.columns(4)
total_global = df_filtrado["Global_Sales"].sum() if not df_filtrado.empty else 0.0
k1.metric("Ventas Globales (M)", f"{total_global:,.2f}")

if "NA_Sales" in df_filtrado.columns:
    k2.metric("Ventas NA (M)", f"{df_filtrado['NA_Sales'].sum():,.2f}")
else:
    k2.metric("Ventas NA (M)", "N/D")

if "EU_Sales" in df_filtrado.columns:
    k3.metric("Ventas EU (M)", f"{df_filtrado['EU_Sales'].sum():,.2f}")
else:
    k3.metric("Ventas EU (M)", "N/D")

if "JP_Sales" in df_filtrado.columns:
    k4.metric("Ventas JP (M)", f"{df_filtrado['JP_Sales'].sum():,.2f}")
else:
    k4.metric("Ventas JP (M)", "N/D")

# --- PESTAÑAS ---
tab_graficas, tab_mapa, tab_tabla, tab_pred, tab_modelos = st.tabs([
    "📊 Gráficas",
    "🗺️ Mapa por Región",
    "📋 Tabla y Exportación",
    "🔮 Simulador y Predicción",
    "🤖 Modelos y Feature Importance"
])

# ==============================================================================
# PESTAÑA 1: GRÁFICAS (EDA)
# ==============================================================================
with tab_graficas:
    if df_filtrado.empty:
        st.warning("No hay registros que coincidan con los filtros seleccionados.")
    else:
        col_g1, col_g2 = st.columns(2)

        with col_g1:
            fig_hist = px.histogram(
                df_filtrado,
                x=metrica_col,
                nbins=35,
                log_x=True,
                title=f"Distribución de {metrica_label} (Escala Logarítmica)",
                labels={metrica_col: f"{metrica_label} (Millones)"}
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_g2:
            genre_agg = (
                df_filtrado.groupby("Genre")[metrica_col]
                .mean()
                .reset_index()
                .sort_values(by=metrica_col, ascending=True)
            )
            fig_gen = px.bar(
                genre_agg,
                x=metrica_col,
                y="Genre",
                orientation="h",
                text_auto=".2f",
                color=metrica_col,
                color_continuous_scale="Teal",
                title=f"Promedio de {metrica_label} por Género"
            )
            st.plotly_chart(fig_gen, use_container_width=True)

        col_g3, col_g4 = st.columns(2)

        with col_g3:
            plat_counts = df_filtrado["Platform"].value_counts()
            plats_valid = plat_counts[plat_counts >= 30].index
            df_p = df_filtrado[df_filtrado["Platform"].isin(plats_valid)] if len(plats_valid) > 0 else df_filtrado
            plat_agg = (
                df_p.groupby("Platform")[metrica_col]
                .mean()
                .reset_index()
                .sort_values(by=metrica_col, ascending=False)
                .head(10)
                .sort_values(by=metrica_col, ascending=True)
            )
            fig_plat = px.bar(
                plat_agg,
                x=metrica_col,
                y="Platform",
                orientation="h",
                text_auto=".2f",
                color=metrica_col,
                color_continuous_scale="Magma",
                title=f"Top 10 Plataformas por Promedio de {metrica_label}"
            )
            st.plotly_chart(fig_plat, use_container_width=True)

        with col_g4:
            pub_counts = df_filtrado["Publisher"].value_counts()
            pubs_valid = pub_counts[pub_counts >= 30].index
            df_pub = df_filtrado[df_filtrado["Publisher"].isin(pubs_valid)] if len(pubs_valid) > 0 else df_filtrado
            pub_agg = (
                df_pub.groupby("Publisher")[metrica_col]
                .mean()
                .reset_index()
                .sort_values(by=metrica_col, ascending=False)
                .head(10)
                .sort_values(by=metrica_col, ascending=True)
            )
            fig_pub = px.bar(
                pub_agg,
                x=metrica_col,
                y="Publisher",
                orientation="h",
                text_auto=".2f",
                color=metrica_col,
                color_continuous_scale="Plasma",
                title=f"Top 10 Publishers por Promedio de {metrica_label}"
            )
            st.plotly_chart(fig_pub, use_container_width=True)

        temporal_data = (
            df_filtrado.groupby("Year")
            .agg(
                Promedio_Metrica=(metrica_col, "mean"),
                Volumen_Lanzamientos=(metrica_col, "count")
            )
            .reset_index()
            .sort_values(by="Year")
        )

        fig_temp = make_subplots(specs=[[{"secondary_y": True}]])
        fig_temp.add_trace(
            go.Scatter(
                x=temporal_data["Year"],
                y=temporal_data["Promedio_Metrica"],
                name=f"Promedio {metrica_label} (M)",
                mode="lines+markers",
                line=dict(color="#1f77b4", width=2)
            ),
            secondary_y=False
        )
        fig_temp.add_trace(
            go.Scatter(
                x=temporal_data["Year"],
                y=temporal_data["Volumen_Lanzamientos"],
                name="Cantidad de Lanzamientos",
                mode="lines+markers",
                line=dict(color="#ff7f0e", dash="dash")
            ),
            secondary_y=True
        )
        fig_temp.update_layout(title_text=f"Evolución Temporal: Promedio de {metrica_label} vs. Lanzamientos")
        fig_temp.update_xaxes(title_text="Año")
        fig_temp.update_yaxes(title_text=f"Promedio {metrica_label} (M)", secondary_y=False)
        fig_temp.update_yaxes(title_text="Cantidad de Lanzamientos", secondary_y=True)
        st.plotly_chart(fig_temp, use_container_width=True)


# ==============================================================================
# PESTAÑA 2: MAPA POR REGIÓN
# ==============================================================================
with tab_mapa:
    st.subheader("Distribución Geográfica por Región")

    cols_reg = [c for c in ["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales"] if c in df_filtrado.columns]

    if cols_reg:
        # Mapeo representativo de países por región de ventas de videojuegos
        region_paises = [
            {"Region": "NA_Sales", "Región": "Norteamérica", "iso_alpha": "USA", "País": "Estados Unidos", "Ventas (M)": float(df_filtrado["NA_Sales"].sum())},
            {"Region": "NA_Sales", "Región": "Norteamérica", "iso_alpha": "CAN", "País": "Canadá", "Ventas (M)": float(df_filtrado["NA_Sales"].sum())},
            {"Region": "EU_Sales", "Región": "Europa", "iso_alpha": "GBR", "País": "Reino Unido", "Ventas (M)": float(df_filtrado["EU_Sales"].sum())},
            {"Region": "EU_Sales", "Región": "Europa", "iso_alpha": "DEU", "País": "Alemania", "Ventas (M)": float(df_filtrado["EU_Sales"].sum())},
            {"Region": "EU_Sales", "Región": "Europa", "iso_alpha": "FRA", "País": "Francia", "Ventas (M)": float(df_filtrado["EU_Sales"].sum())},
            {"Region": "JP_Sales", "Región": "Japón", "iso_alpha": "JPN", "País": "Japón", "Ventas (M)": float(df_filtrado["JP_Sales"].sum())},
        ]
        df_mapa = pd.DataFrame(region_paises)
        fig_mapa = px.choropleth(
            df_mapa,
            locations="iso_alpha",
            color="Ventas (M)",
            hover_name="País",
            hover_data={"Región": True, "Ventas (M)": ":.2f", "iso_alpha": False},
            color_continuous_scale="Blues",
            title="Ventas Acumuladas por Región (Millones de copias)"
        )
        st.plotly_chart(fig_mapa, use_container_width=True)

        df_reg_resumen = pd.DataFrame([
            {"Región": c.replace("_Sales", ""), "Ventas Totales (M)": round(float(df_filtrado[c].sum()), 2)}
            for c in cols_reg
        ])
        st.dataframe(df_reg_resumen, use_container_width=True, hide_index=True)
    else:
        st.info(
            "El archivo `vgsales_gameSales2_clean.csv` cargado contiene `Global_Sales` "
            f"(total filtrado: **{total_global:,.2f} M**), pero no incluye las columnas "
            "`NA_Sales`, `EU_Sales`, `JP_Sales` ni `Other_Sales`."
        )
        top_plats = (
            df_filtrado.groupby("Platform")["Global_Sales"]
            .sum()
            .reset_index()
            .sort_values(by="Global_Sales", ascending=False)
            .head(12)
        )
        fig_reg_alt = px.bar(
            top_plats,
            x="Platform",
            y="Global_Sales",
            text_auto=".2f",
            title="Ventas Globales Acumuladas por Plataforma (Top 12)"
        )
        st.plotly_chart(fig_reg_alt, use_container_width=True)


# ==============================================================================
# PESTAÑA 3: TABLA Y EXPORTACIÓN
# ==============================================================================
with tab_tabla:
    st.subheader(f"Detalle de Videojuegos ({len(df_filtrado):,} registros)")

    csv_export = df_filtrado.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar datos filtrados (CSV)",
        data=csv_export,
        file_name="videojuegos_filtrados.csv",
        mime="text/csv"
    )

    st.dataframe(df_filtrado, use_container_width=True, hide_index=True)


# ==============================================================================
# PESTAÑA 4: SIMULADOR Y PREDICCIÓN (GRADIENT BOOSTING + FE)
# ==============================================================================
with tab_pred:
    st.subheader("Simulador de Ventas Globales (`Global_Sales`)")
    st.write("Prueba el modelo **Gradient Boosting con Feature Engineering** con tus propios parámetros o con los casos de uso.")

    col_b1, col_b2, col_b3, col_b4 = st.columns(4)

    if "sel_plat" not in st.session_state:
        st.session_state.sel_plat = "PS4" if "PS4" in todas_plataformas else todas_plataformas[0]
        st.session_state.sel_anio = 2024
        st.session_state.sel_gen = "Action" if "Action" in todos_generos else todos_generos[0]
        st.session_state.sel_pub = "Nintendo" if "Nintendo" in todos_publishers else todos_publishers[0]
        st.session_state.nota_caso = "Caso 1: Nuevo lanzamiento de Acción de Nintendo en PS4 (2024)."

    if col_b1.button("1. Nintendo en PS4 (2024)", use_container_width=True):
        st.session_state.sel_plat = "PS4"
        st.session_state.sel_anio = 2024
        st.session_state.sel_gen = "Action"
        st.session_state.sel_pub = "Nintendo"
        st.session_state.nota_caso = "Caso 1: Nuevo lanzamiento de Acción de Nintendo en PS4 (2024)."

    if col_b2.button("2. GTA V en X360 (2013)", use_container_width=True):
        st.session_state.sel_plat = "X360"
        st.session_state.sel_anio = 2013
        st.session_state.sel_gen = "Action"
        st.session_state.sel_pub = "Take-Two Interactive"
        st.session_state.nota_caso = "Caso 3 (Real): Grand Theft Auto V en X360 (2013) registró 16.38M en el dataset."

    if col_b3.button("3. Nintendo Strategy PC", use_container_width=True):
        st.session_state.sel_plat = "PC"
        st.session_state.sel_anio = 2015
        st.session_state.sel_gen = "Strategy"
        st.session_state.sel_pub = "Nintendo"
        st.session_state.nota_caso = "Caso 4A: Publisher con alto promedio en plataforma y género menos común."

    if col_b4.button("4. Take-Two Adventure PSP", use_container_width=True):
        st.session_state.sel_plat = "PSP"
        st.session_state.sel_anio = 2011
        st.session_state.sel_gen = "Adventure"
        st.session_state.sel_pub = "Take-Two Interactive"
        st.session_state.nota_caso = "Caso 4B: Take-Two Interactive en plataforma y género de menor volumen."

    st.info(st.session_state.nota_caso)

    col_in1, col_in2 = st.columns([1, 1.3])

    with col_in1:
        plataforma_pred = st.selectbox(
            "Plataforma (`Platform`)",
            todas_plataformas,
            index=todas_plataformas.index(st.session_state.sel_plat) if st.session_state.sel_plat in todas_plataformas else 0,
            key="pred_plat"
        )
        genero_pred = st.selectbox(
            "Género (`Genre`)",
            todos_generos,
            index=todos_generos.index(st.session_state.sel_gen) if st.session_state.sel_gen in todos_generos else 0,
            key="pred_gen"
        )
        publisher_pred = st.selectbox(
            "Distribuidor (`Publisher`)",
            todos_publishers,
            index=todos_publishers.index(st.session_state.sel_pub) if st.session_state.sel_pub in todos_publishers else 0,
            key="pred_pub"
        )
        anio_pred = st.slider(
            "Año de lanzamiento (`Year`)",
            min_value=1980,
            max_value=2026,
            value=st.session_state.sel_anio,
            key="pred_anio"
        )

    res = predecir_juego(plataforma_pred, anio_pred, genero_pred, publisher_pred, art)

    with col_in2:
        st.markdown("### 🔮 Resultado de la Predicción")
        st.metric(
            label="Ventas Globales Estimadas (`Global_Sales`)",
            value=f"{res['prediccion']:.3f} Millones de unidades",
            delta=f"{res['prediccion'] - art['global_mean']:+.3f} M vs promedio global ({art['global_mean']:.2f} M)"
        )

        f1, f2 = st.columns(2)
        f1.metric("`Publisher_Sales_Mean`", f"{res['pub_sales']:.2f} M")
        f1.metric("`Platform_Popularity`", f"{res['plat_pop']:,} juegos")
        f2.metric("`Genre_Popularity`", f"{res['gen_pop']:,} juegos")
        f2.metric("`Years_Since_1980`", f"{res['years_since']} años")

        coincidencias = df[
            (df["Platform"] == plataforma_pred) &
            (df["Year"] == anio_pred) &
            (df["Genre"] == genero_pred) &
            (df["Publisher"] == publisher_pred)
        ]
        if not coincidencias.empty:
            st.markdown("**Registros reales con esta combinación en el dataset:**")
            st.dataframe(
                coincidencias.sort_values(by="Global_Sales", ascending=False).head(5),
                use_container_width=True,
                hide_index=True
            )

    st.divider()
    st.subheader("📈 Escenarios What-If: Plataforma y Año")
    col_w1, col_w2 = st.columns(2)

    with col_w1:
        plats_comp = [p for p in ["PS4", "Wii", "PC", "X360", "DS", "PS2"] if p in todas_plataformas]
        if plataforma_pred not in plats_comp:
            plats_comp.insert(0, plataforma_pred)
        df_comp_plat = pd.DataFrame([
            {
                "Plataforma": p,
                "Ventas Predichas (M)": predecir_juego(p, anio_pred, genero_pred, publisher_pred, art)["prediccion"]
            }
            for p in plats_comp
        ])
        fig_plat = px.bar(
            df_comp_plat,
            x="Plataforma",
            y="Ventas Predichas (M)",
            text_auto=".3f",
            color="Ventas Predichas (M)",
            color_continuous_scale="Viridis",
            title=f"Variación por Plataforma ({anio_pred}, {genero_pred}, {publisher_pred})"
        )
        st.plotly_chart(fig_plat, use_container_width=True)

    with col_w2:
        anios_comp = [1995, 2000, 2005, 2010, 2015, 2020, 2024]
        df_comp_anio = pd.DataFrame([
            {
                "Año": y_val,
                "Ventas Predichas (M)": predecir_juego(plataforma_pred, y_val, genero_pred, publisher_pred, art)["prediccion"]
            }
            for y_val in anios_comp
        ])
        fig_anio = px.line(
            df_comp_anio,
            x="Año",
            y="Ventas Predichas (M)",
            markers=True,
            title=f"Variación por Año ({plataforma_pred}, {genero_pred}, {publisher_pred})"
        )
        fig_anio.update_traces(line=dict(width=3))
        st.plotly_chart(fig_anio, use_container_width=True)


# ==============================================================================
# PESTAÑA 5: MODELOS E IMPORTANCIA DE VARIABLES
# ==============================================================================
with tab_modelos:
    st.subheader("Comparativa de Modelos Base")
    st.dataframe(art["df_resultados_base"], use_container_width=True, hide_index=True)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        fig_r2 = px.bar(
            art["df_resultados_base"],
            x="Modelo",
            y="R² (Mayor es mejor)",
            title="Coeficiente de Determinación (R²)",
            text_auto=".4f",
            color="Modelo"
        )
        st.plotly_chart(fig_r2, use_container_width=True)

    with col_m2:
        fig_mae = px.bar(
            art["df_resultados_base"],
            x="Modelo",
            y="MAE (Menor es mejor)",
            title="Error Absoluto Medio (MAE en Millones)",
            text_auto=".4f",
            color="Modelo"
        )
        st.plotly_chart(fig_mae, use_container_width=True)

    st.divider()
    st.subheader("Importancia Relativa de Variables (Gradient Boosting con FE)")
    imp_df = art["importancia_df"].copy()
    imp_df["Porcentaje"] = (imp_df["Importancia"] * 100).map("{:.2f}%".format)

    fig_imp = px.bar(
        imp_df,
        x="Importancia",
        y="Variable",
        orientation="h",
        text="Porcentaje",
        color="Importancia",
        color_continuous_scale="Mako",
        title="Peso Predictivo de cada Variable"
    )
    fig_imp.update_traces(textposition="outside")
    fig_imp.update_layout(xaxis_range=[0, imp_df["Importancia"].max() + 0.06])
    st.plotly_chart(fig_imp, use_container_width=True)
