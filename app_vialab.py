"""
VIALAB — App de predicción de siniestros viales
Carga los modelos generados por el notebook (modelo_ocurrencia.pkl y modelo_mortalidad.pkl)
y los insumos de datos_app.json (historial congelado, festivos, umbrales y acciones aprobados,
mortalidad según el contexto, puntos críticos, métricas y comunas).

Ejecutar:
    streamlit run app_vialab.py
"""

import html
import json
import math
import unicodedata
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ── Configuración ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VIALAB · Predicción de Siniestros",
    page_icon="🚦",
    layout="centered",
)

DIR = Path(__file__).parent  # carpeta donde está este archivo

# ── Carga de modelos y datos ───────────────────────────────────────────────────
@st.cache_resource
def cargar(nombre):
    ruta = DIR / nombre
    if not ruta.exists():
        return None
    return joblib.load(ruta)

@st.cache_resource
def cargar_datos():
    ruta = DIR / "datos_app.json"
    if not ruta.exists():
        return None
    return json.loads(ruta.read_text(encoding="utf-8"))

art_occ = cargar("modelo_ocurrencia.pkl")
art_sev = cargar("modelo_mortalidad.pkl")
DATOS = cargar_datos()

# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🚦 VIALAB · Predicción de Siniestros")
st.caption("VIALAB · Predicción de siniestros ciudad de Neiva")

if art_occ is None or art_sev is None or DATOS is None:
    st.error(
        "No se encontraron los archivos de modelos o de datos.\n\n"
        "Copia `modelo_ocurrencia.pkl`, `modelo_mortalidad.pkl` y `datos_app.json` "
        "en la misma carpeta que este archivo."
    )
    st.stop()

# ── Parámetros aprobados por el equipo ─────────────────────────────────────────
UMB_ALTA = DATOS["umbrales"]["ocurrencia_alta"]     # percentil 90 de 2024
UMB_MEDIA = DATOS["umbrales"]["ocurrencia_media"]   # percentil 70 de 2024
UMB_MORT = DATOS["umbrales"].get("mortalidad_alta") # percentil 75 de 2024 (mortalidad según el contexto)
UMB_MORT_MES = DATOS["umbrales"].get("mortalidad_alta_por_mes", {})  # percentil 75 de cada mes de 2024
ACCIONES = DATOS.get("acciones", {})                # matriz de 6 acciones: ocurrencia × mortalidad
CTX = DATOS.get("mortalidad_contexto")              # coeficientes de la mortalidad según el contexto
PUNTOS = DATOS.get("puntos_criticos", [])           # sitios con 4 o más siniestros con víctimas a menos de 150 m
METRICAS = DATOS.get("metricas")
FICHA = DATOS.get("ficha_tecnica")                  # protocolo, comparación de modelos y variables probadas
PROT = (FICHA or {}).get("protocolo", {})
ANIO_1, ANIO_2 = PROT.get("prueba", "2025"), PROT.get("fuera_de_tiempo", "2026")   # años de evaluación
ANIO_2_CORTO = ANIO_2.split(" (")[0]                # «2026 (hasta el 20/09/2026)» → «2026»
VF = PROT.get("validacion_final")                   # «21/09/2026 al 28/11/2026»: periodo que ningún modelo vio
PCTL = DATOS["umbrales"].get("percentiles", {"ocurrencia_alta": 90, "ocurrencia_media": 70, "mortalidad_alta": 75})
PREV = DATOS["prevalencia_ocurrencia"]              # tasa base por comuna y franja
CORTE = date.fromisoformat(DATOS["historial_hasta"])
DIAS_AVISO = 45                                     # días después del corte desde los que la app avisa
FESTIVOS = set(DATOS["festivos"])
COMUNAS = {c["id"]: c for c in DATOS["comunas"]}
DIAS_SEMANA = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
FRANJAS = ["00-04", "04-08", "08-12", "12-16", "16-20", "20-24"]
MESES_NOMBRE = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
                "septiembre", "octubre", "noviembre", "diciembre"]
HOY = datetime.now(timezone(timedelta(hours=-5))).date()   # fecha de Colombia (el servidor trabaja en UTC)
HAY_PLAN = CTX is not None and UMB_MORT is not None and len(ACCIONES) == 6

CATS = art_occ["cats"]
COMUNAS_MODELO = CATS.get("comuna", sorted(COMUNAS))
FRANJAS_MODELO = CATS.get("franja_horaria", FRANJAS)

COLORES = {"Alta": "#e74c3c", "Media": "#f39c12", "Baja": "#2ecc71"}
COLOR_ST = {"Alta": "red", "Media": "orange", "Baja": "green"}
ICONO = {"Alta": "🔴", "Media": "🟡", "Baja": "🟢"}
ADJETIVO = {"Alta": "alto", "Media": "medio", "Baja": "bajo"}

# ── Utilidades ─────────────────────────────────────────────────────────────────
def predecir(art, fila: dict) -> float:
    df = pd.DataFrame([fila])[art["cols"]]
    X  = art["pre"].transform(df)
    return float(art["mod"].predict_proba(X)[0, 1])

def predecir_lote(art, filas: list) -> np.ndarray:
    """Predice varias filas en una sola llamada (más rápido que una por una)."""
    df = pd.DataFrame(filas)[art["cols"]]
    return art["mod"].predict_proba(art["pre"].transform(df))[:, 1]

def pct(x: float, decimales: int = 1) -> str:
    """Porcentaje con coma decimal: 0.0437 → «4,4 %»."""
    return f"{x * 100:.{decimales}f}".replace(".", ",") + " %"

def numero(x: float, decimales: int = 1) -> str:
    return f"{x:.{decimales}f}".replace(".", ",")

def miles(n: int) -> str:
    return f"{n:,}".replace(",", ".")

def cantidad(n: int, uno: str, varios: str) -> str:
    return f"{n} {uno if n == 1 else varios}"

def numero_corto(x: float) -> str:
    """0.1 → «0,1»; 10.0 → «10»."""
    return f"{x:g}".replace(".", ",")

def con_signo(x: float, decimales: int = 4) -> str:
    """Diferencia con signo: 0.0012 → «+0,0012»; −0.0036 → «−0,0036»."""
    x = 0.0 if abs(x) < 0.5 * 10 ** -decimales else x
    return ("+" if x >= 0 else "−") + numero(abs(x), decimales)

def lista_es(items: list) -> str:
    """["08", "09", "10"] → «08, 09 y 10»."""
    items = [str(x) for x in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " y " + items[-1]

def uno_de_cada(p: float) -> str:
    """0.0348 → «1 de cada 29»."""
    return f"1 de cada {round(1 / p)}" if p > 0 else "ninguno"

def tabla_md(encabezados: list, filas: list) -> str:
    return ("| " + " | ".join(encabezados) + " |\n|" + "---|" * len(encabezados) + "\n"
            + "\n".join("| " + " | ".join(str(c) for c in f) + " |" for f in filas))

def sin_tildes(texto: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", texto)
                   if unicodedata.category(ch) != "Mn").lower()

def nombre_dia(fecha: date, categorias) -> str:
    """Nombre del día tal como lo escribió el entrenamiento (con o sin tilde)."""
    buscado = DIAS_SEMANA[fecha.weekday()]
    for c in categorias:
        if sin_tildes(c) == buscado:
            return c
    return buscado

def es_festivo(fecha: date) -> bool:
    return fecha.isoformat() in FESTIVOS

def historial(comuna: str, franja: str):
    """Siniestros con víctimas: 90 días en la comuna y franja, 90 y 365 días en la comuna."""
    return DATOS["historial"][comuna][franja]

def nivel_ocurrencia(p: float) -> str:
    if p >= UMB_ALTA:
        return "Alta"
    if p >= UMB_MEDIA:
        return "Media"
    return "Baja"

def nombre_comuna(cid: str) -> str:
    c = COMUNAS.get(str(cid))
    return f"Comuna {cid} ({c['nombre']})" if c else f"Comuna {cid}"

def fila_ocurrencia(comuna, franja, dia, mes, festivo, h):
    return {
        "hist_victimas_90d_comuna_franja": h[0],
        "hist_victimas_90d_comuna":        h[1],
        "hist_victimas_365d_comuna":       h[2],
        "festivo":                         int(festivo),
        "comuna":                          comuna,
        "franja_horaria":                  franja,
        "dia_semana":                      dia,
        "mes":                             mes,
        "franja_dia":                      franja + "_" + dia,
    }

# ── Mortalidad según el contexto, acción recomendada y reparto ─────────────────
def _coef(tabla: dict, clave: str) -> float:
    """Coeficiente de una categoría (los días se comparan sin tildes)."""
    if clave in tabla:
        return tabla[clave]
    for k, v in tabla.items():
        if sin_tildes(k) == sin_tildes(clave):
            return v
    return 0.0

def mortalidad_contexto(comuna, franja, dia, mes, festivo) -> float:
    """Probabilidad de que un siniestro con víctimas sea mortal, según la comuna, la franja, el día,
    el mes y si es festivo. Es una regresión logística sin pesos; se conoce antes del turno."""
    z = (CTX["intercepto"] + CTX["festivo"] * int(festivo) + _coef(CTX["comuna"], comuna)
         + _coef(CTX["franja"], franja) + _coef(CTX["dia"], dia) + _coef(CTX["mes"], mes))
    return 1 / (1 + math.exp(-z))

def umbral_mortalidad(mes: str) -> float:
    """Umbral de la señal de mortalidad: el de ese mes si existe; si no, el fijo anual."""
    return UMB_MORT_MES.get(mes, UMB_MORT)

def nivel_mortalidad(pm: float, mes: str) -> str:
    return "Alta" if pm >= umbral_mortalidad(mes) else "Normal"

def accion(nivel: str, nivel_m: str) -> str:
    return ACCIONES.get(f"{nivel}|{nivel_m}", "")

def texto_mortalidad(pm: float, nivel_m: str, mes: str) -> str:
    return (f"Señal de mortalidad {'alta' if nivel_m == 'Alta' else 'normal'} para esta comuna, franja, día y mes: "
            f"si ocurre un siniestro con víctimas, la probabilidad estimada de que sea mortal es del {pct(pm)} "
            f"(en {MESES_NOMBRE[int(mes) - 1]} la señal se activa desde el {pct(umbral_mortalidad(mes))}). "
            "Orienta el tipo de acción, pero no cambia el reparto de recursos.")

def turno(fecha: date, franja: str, festivo: bool) -> list:
    """Todas las comunas de una franja, de mayor a menor probabilidad de ocurrencia."""
    dia = nombre_dia(fecha, CATS.get("dia_semana", DIAS_SEMANA))
    mes = f"{fecha.month:02d}"
    comunas = [c for c in COMUNAS_MODELO if c in DATOS["historial"]]
    probs = predecir_lote(art_occ, [fila_ocurrencia(c, franja, dia, mes, festivo, historial(c, franja))
                                    for c in comunas])
    filas = []
    for c, p in zip(comunas, probs):
        nivel = nivel_ocurrencia(p)
        pm = mortalidad_contexto(c, franja, dia, mes, festivo)
        nivel_m = nivel_mortalidad(pm, mes)
        filas.append({"comuna": c, "p": float(p), "nivel": nivel, "pm": pm, "nivel_m": nivel_m,
                      "accion": accion(nivel, nivel_m)})
    return sorted(filas, key=lambda r: -r["p"])

def repartir(total: int, pesos: list) -> list:
    """Reparte un número entero en proporción a los pesos (método del resto mayor)."""
    suma = sum(pesos) or 1
    crudo = [w / suma * total for w in pesos]
    base = [int(v) for v in crudo]
    resto = total - sum(base)
    orden = sorted(range(len(pesos)), key=lambda i: crudo[i] - base[i], reverse=True)
    for i in orden[:resto]:
        base[i] += 1
    return base

def puntos_de(comuna: str, franja: str, n: int = 3) -> list:
    """Puntos críticos de una comuna, primero los que más siniestros tienen en la franja."""
    i = FRANJAS.index(franja) if franja in FRANJAS else 0
    candidatos = [p for p in PUNTOS if p["comuna"] == comuna]
    return sorted(candidatos, key=lambda p: (-p["franjas"][i], -p["n"]))[:n]

def enlace_ver(p: dict) -> str:
    return f"https://www.google.com/maps/search/?api=1&query={p['lat']},{p['lon']}"

def enlace_ruta(p: dict) -> str:
    return f"https://www.google.com/maps/dir/?api=1&destination={p['lat']},{p['lon']}&travelmode=driving"

def aviso_corte(fecha: date):
    dias = (fecha - CORTE).days
    if dias > DIAS_AVISO:
        st.warning(
            f"El historial reciente llega hasta el {CORTE:%d/%m/%Y} (último corte del Observatorio). "
            f"La fecha elegida está {dias} días después: la predicción usa ese historial y puede estar "
            "desactualizada hasta que se cargue un corte nuevo."
        )
    elif dias < 0:
        st.info(
            f"La fecha es anterior al corte del {CORTE:%d/%m/%Y}: la predicción usa el historial de ese "
            "corte, no el que había en esa fecha."
        )

APROBADOS = DATOS["umbrales"].get("aprobados")
REGLA_NIVELES = (
    f"Riesgo alto: {pct(UMB_ALTA)} o más (el {100 - PCTL['ocurrencia_alta']} % de comunas y horarios con más riesgo "
    f"en {DATOS['umbrales'].get('anio_referencia', 2024)}) · medio: {pct(UMB_MEDIA)} a {pct(UMB_ALTA)} · "
    f"bajo: menos de {pct(UMB_MEDIA)}."
    + (f" Niveles aprobados por el equipo el {date.fromisoformat(APROBADOS):%d/%m/%Y}." if APROBADOS else "")
)

st.caption(f"Historial de siniestros con víctimas al {CORTE:%d/%m/%Y}. "
           "Las predicciones son por franja de 4 horas para preparar cada turno; no son en tiempo real.")

tab_inicio, tab_occ, tab_mapa, tab_plan, tab_sev, tab_info = st.tabs(
    ["🏠 Inicio", "🗺️ Ocurrencia", "🔥 Mapa de riesgo", "📋 Plan del turno", "🚑 Severidad", "ℹ️ Cómo funciona"]
)

# ═══════════════════════════════════════════════════════════════════════════════
# INICIO: PARA QUIÉN Y CUÁNDO
# ═══════════════════════════════════════════════════════════════════════════════
EJEMPLO_FRANJA = "16-20" if "16-20" in FRANJAS_MODELO else FRANJAS_MODELO[0]
EJEMPLO_AGENTES, EJEMPLO_UNIDADES, EJEMPLO_ZONAS = 6, 2, 3   # mismos valores iniciales del Plan del turno

def texto_franja(franja: str) -> str:
    """«16-20» → «de 16 a 20»."""
    a, _, b = franja.partition("-")
    return f"de {a} a {b}" if b else franja

with tab_inicio:
    st.subheader("Para quién es VIALAB")
    st.markdown(
        "VIALAB ayuda a la **Secretaría de Movilidad de Neiva** a decidir dónde y cómo ubicar los operativos "
        "preventivos de tránsito en cada turno."
    )

    col1, col2, col3 = st.columns(3)
    with col1.container(border=True):
        st.markdown("**¿Quién la usa?**  \nQuien programa los operativos de la Secretaría de Movilidad.")
    with col2.container(border=True):
        st.markdown("**¿Cuándo?**  \nAntes de cada turno, por franjas de 4 horas. No es una herramienta en tiempo real.")
    with col3.container(border=True):
        st.markdown("**¿Qué decide?**  \nDónde priorizar, qué acción hacer y cómo repartir agentes y unidades.")
    st.caption("La herramienta propone y el funcionario decide.")

    if METRICAS:
        m25, m26 = METRICAS["ocurrencia"]["prueba_2025"], METRICAS["ocurrencia"]["fuera_2026"]
        mvf = METRICAS["ocurrencia"].get("validacion_final") if VF else None
        st.markdown("#### Qué valor genera")
        valor = (
            "Si la Secretaría atiende solo el **10 %** de las comunas y horarios con más riesgo, ahí ocurrió el "
            f"**{pct(m25['recall_10'], 0)}** de los casos con víctimas de 2025 y el "
            f"**{pct(m26['recall_10'], 0)}** de los de 2026. Ordenando solo por el historial reciente, sería el "
            f"{pct(m25['recall_10_historial'], 0)} y el {pct(m26['recall_10_historial'], 0)}."
        )
        if mvf:
            valor += (f" En la validación final, con los datos del {VF}, que no se usaron para construir ni ajustar "
                      f"nada, fue el **{pct(mvf['recall_10'], 0)}** (historial: {pct(mvf['recall_10_historial'], 0)}).")
        st.markdown(valor)
        periodos = [(ANIO_1, m25), (ANIO_2, m26)] + ([("Validación final", mvf)] if mvf else [])
        st.caption("Casos con víctimas encontrados en el 10 % de comunas y horarios con más riesgo:")
        for col, (anio, m) in zip(st.columns(len(periodos)), periodos):
            ganancia = round(100 * m["recall_10"]) - round(100 * m["recall_10_historial"])
            col.metric(anio, pct(m["recall_10"], 0),
                       delta=f"{ganancia} puntos más que el historial", delta_color="normal")

    st.markdown("#### Cómo se usa")
    st.markdown(
        "1. En **Plan del turno**, elija la fecha y la franja del turno.\n"
        "2. Revise las comunas priorizadas, su nivel de riesgo y la acción recomendada. En **Mapa de riesgo** "
        "puede verlas sobre la ciudad.\n"
        "3. Indique los agentes y las unidades disponibles y descargue el plan."
    )

    if HAY_PLAN:
        ejemplo = turno(HOY, EJEMPLO_FRANJA, es_festivo(HOY))[:EJEMPLO_ZONAS]
        ag_ej = repartir(EJEMPLO_AGENTES, [r["p"] for r in ejemplo])
        un_ej = repartir(EJEMPLO_UNIDADES, [r["p"] for r in ejemplo])
        dia_ej = nombre_dia(HOY, CATS.get("dia_semana", DIAS_SEMANA))
        st.markdown(
            f"**Ejemplo de hoy:** {dia_ej} {HOY:%d/%m/%Y}, {texto_franja(EJEMPLO_FRANJA)}, con "
            f"{cantidad(EJEMPLO_AGENTES, 'agente', 'agentes')} y "
            f"{cantidad(EJEMPLO_UNIDADES, 'unidad móvil', 'unidades móviles')}."
        )
        st.markdown(
            "| Prioridad | Comuna | Riesgo | Agentes | Unidades | Acción recomendada |\n|---|---|---|---|---|---|\n"
            + "\n".join(
                f"| {i} | {nombre_comuna(r['comuna'])} | {ADJETIVO[r['nivel']].capitalize()} | {a} | {u} | {r['accion']} |"
                for i, (r, a, u) in enumerate(zip(ejemplo, ag_ej, un_ej), 1)
            )
        )
        nota = "El ejemplo se calcula con la fecha de hoy y el mismo procedimiento del Plan del turno."
        if (HOY - CORTE).days > DIAS_AVISO:
            nota += f" Usa el historial de siniestros al {CORTE:%d/%m/%Y}."
        st.caption(nota)

    st.markdown("Las métricas, los errores y los límites del sistema están en **Cómo funciona**.")

# ═══════════════════════════════════════════════════════════════════════════════
# OCURRENCIA
# ═══════════════════════════════════════════════════════════════════════════════
with tab_occ:
    st.subheader("¿Habrá al menos un siniestro con víctimas?")
    st.caption("Por comuna y franja de 4 horas")

    cats = CATS

    col1, col2 = st.columns(2)
    with col1:
        fecha = st.date_input("Fecha del turno", value=HOY, format="DD/MM/YYYY", key="o_fecha")
        comuna = st.selectbox("Comuna", COMUNAS_MODELO, format_func=nombre_comuna, key="o_comuna")
        franja = st.selectbox("Franja horaria", FRANJAS_MODELO, key="o_franja")
    dia = nombre_dia(fecha, cats.get("dia_semana", DIAS_SEMANA))
    mes = f"{fecha.month:02d}"
    with col2:
        festivo = st.checkbox("Día festivo", value=es_festivo(fecha), key=f"o_fest_{fecha}")
        st.markdown(f"**Día:** {dia}")
        st.markdown(f"**Historial al {CORTE:%d/%m/%Y}** (siniestros con víctimas)")
        h_real = historial(comuna, franja)
        if st.checkbox("Probar otro historial (escenario)", key="o_ajustar"):
            clave = f"{comuna}_{franja}"
            h = [
                st.number_input("90 días — comuna y franja", 0, value=int(h_real[0]), key=f"o_h0_{clave}"),
                st.number_input("90 días — comuna",          0, value=int(h_real[1]), key=f"o_h1_{clave}"),
                st.number_input("365 días — comuna",         0, value=int(h_real[2]), key=f"o_h2_{clave}"),
            ]
        else:
            h = h_real
            st.markdown(f"90 días en la comuna y franja: **{h[0]}**  \n"
                        f"90 días en la comuna: **{h[1]}**  \n"
                        f"365 días en la comuna: **{h[2]}**")

    aviso_corte(fecha)

    if st.button("Calcular el riesgo", type="primary", key="btn_ocurrencia"):
        prob = predecir(art_occ, fila_ocurrencia(comuna, franja, dia, mes, festivo, h))
        nivel = nivel_ocurrencia(prob)
        st.divider()
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Riesgo estimado", pct(prob))
        with c2:
            st.markdown(f"### :{COLOR_ST[nivel]}[{ICONO[nivel]} Riesgo {ADJETIVO[nivel]}]")
            veces = prob / PREV
            st.caption(f"{numero(veces)} veces el promedio de la ciudad ({pct(PREV)})" if veces >= 1.05 else
                       f"Por debajo del promedio de la ciudad ({pct(PREV)})" if veces <= 0.95 else
                       f"Similar al promedio de la ciudad ({pct(PREV)})")
        if HAY_PLAN:
            pm = mortalidad_contexto(comuna, franja, dia, mes, festivo)
            nivel_m = nivel_mortalidad(pm, mes)
            st.markdown(f"**Acción recomendada:** {accion(nivel, nivel_m)}")
            st.caption(texto_mortalidad(pm, nivel_m, mes))
        st.caption(REGLA_NIVELES)

# ═══════════════════════════════════════════════════════════════════════════════
# SEVERIDAD (ANÁLISIS)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_sev:
    st.subheader("¿Qué hace mortal un siniestro con víctimas?")
    st.caption(
        "Análisis de severidad. Usa datos que solo se conocen después del siniestro (clase de evento, "
        "actores, vehículos), así que sirve para explicar y orientar la pedagogía, no para planear operativos."
    )

    cats2 = art_sev["cats"]
    umbral = art_sev.get("umbral", 0.5)

    col1, col2 = st.columns(2)
    with col1:
        franja2 = st.selectbox("Franja horaria ", cats2.get("franja_horaria", FRANJAS))
        dias2 = cats2.get("nombre_dia", ["lunes","martes","miércoles","jueves","viernes","sábado","domingo"])
        dia2 = st.selectbox("Día de la semana ", dias2)
        meses2 = cats2.get("mes", [f"{m:02d}" for m in range(1, 13)])
        mes2 = st.selectbox("Mes ", meses2)
        comuna2 = st.selectbox("Comuna ", cats2.get("comuna_norm", [str(i).zfill(2) for i in range(1, 11)]),
                               format_func=lambda c: nombre_comuna(c) if c in COMUNAS else c)
        tipo_via = st.selectbox("Tipo de vía", cats2.get("tipo_via", ["VIA_URBANA", "VIA_RURAL"]))
        clase_evento = st.selectbox("Clase de evento", cats2.get("clase_evento", ["ATROPELLO","CHOQUE_VEHICULO","CHOQUE_OBJETO_FIJO","CAIDA_OCUPANTE","INCENDIO"]))

    with col2:
        n_vehiculos = st.number_input("Número de vehículos", 1, 10, value=2)
        edad_min = st.number_input("Edad mínima conductor", 14, 100, value=30)
        edad_max = st.number_input("Edad máxima conductor", 14, 100, value=40)
        festivo2 = st.checkbox("Día festivo ", key="fest2")
        st.markdown("**Actores involucrados**")
        col_a, col_b = st.columns(2)
        with col_a:
            moto  = st.checkbox("Motocicleta")
            peat  = st.checkbox("Peatón")
            bici  = st.checkbox("Bicicleta")
            carga = st.checkbox("Vehículo de carga")
        with col_b:
            tc    = st.checkbox("Transporte colectivo")
            sp    = st.checkbox("Servicio público")
            cond  = st.checkbox("Conductora mujer")

    if st.button("Evaluar severidad", type="primary", key="btn_severidad"):
        fila2 = {
            "n_vehiculos":              n_vehiculos,
            "edad_min_conductor":       float(edad_min),
            "edad_max_conductor":       float(edad_max),
            "festivo":                  int(festivo2),
            "hay_motocicleta":          int(moto),
            "hay_peaton":               int(peat),
            "hay_bicicleta":            int(bici),
            "hay_vehiculo_carga":       int(carga),
            "hay_transporte_colectivo": int(tc),
            "hay_servicio_publico":     int(sp),
            "hay_conductora":           int(cond),
            "franja_horaria":           franja2,
            "nombre_dia":               dia2,
            "mes":                      mes2,
            "comuna_norm":              comuna2,
            "tipo_via":                 tipo_via,
            "clase_evento":             clase_evento,
        }
        puntaje = predecir(art_sev, fila2)
        st.divider()
        if puntaje >= umbral:
            st.markdown("### :red[🔴 Alerta de mortalidad alta]")
        else:
            st.markdown("### :green[🟢 Sin alerta de mortalidad alta]")
        nota_sev = ("El modelo está ajustado para no dejar pasar casos mortales: su resultado es un puntaje de alerta, "
                    "no una probabilidad.")
        if METRICAS:
            s25, s26 = METRICAS["severidad"]["prueba_2025"], METRICAS["severidad"]["fuera_2026"]
            nota_sev += (f" Con este criterio detectó el {pct(s25['sensibilidad'], 0)} de los siniestros mortales de "
                         f"2025 y el {pct(s26['sensibilidad'], 0)} de los de 2026.")
            svf = METRICAS["severidad"].get("validacion_final") if VF else None
            if svf:
                nota_sev += (f" En la validación final ({VF}) detectó {round(svf['sensibilidad'] * svf['positivos'])} "
                             f"de los {svf['positivos']}; es una cifra provisional, porque las clínicas pueden reportar "
                             "fallecidos tarde.")
        st.caption(nota_sev)
        st.caption(f"Puntaje de alerta: {numero(puntaje, 2)}. La alerta se activa desde {numero(umbral, 2)}.")

# ═══════════════════════════════════════════════════════════════════════════════
# MAPA DE RIESGO
# ═══════════════════════════════════════════════════════════════════════════════
with tab_mapa:
    st.subheader("Mapa de riesgo por comuna")
    st.caption("Calcula el riesgo de todas las comunas y franjas en la fecha elegida, con el historial reciente de "
               "cada comuna.")

    try:
        import folium
        import plotly.graph_objects as go
        libs_ok = True
    except ImportError:
        libs_ok = False

    if not libs_ok:
        st.warning("Faltan las librerías del mapa (folium y plotly). Instálelas con `pip install -r requirements.txt`.")
    else:
        comunas_lista = [c for c in COMUNAS_MODELO if c in DATOS["historial"]]
        franjas_lista = FRANJAS_MODELO

        col1, col2 = st.columns(2)
        with col1:
            fecha_m = st.date_input("Fecha del turno", value=HOY, format="DD/MM/YYYY", key="m_fecha")
            franja_m = st.selectbox("Franja horaria (para el mapa)", franjas_lista, key="m_franja")
        dia_m = nombre_dia(fecha_m, CATS.get("dia_semana", DIAS_SEMANA))
        mes_m = f"{fecha_m.month:02d}"
        with col2:
            festivo_m = st.checkbox("Día festivo", value=es_festivo(fecha_m), key=f"m_fest_{fecha_m}")
            st.markdown(f"**Día:** {dia_m}")
            ver_puntos = bool(PUNTOS) and st.checkbox("Mostrar puntos críticos", value=True, key="m_puntos")

        aviso_corte(fecha_m)

        if st.button("Generar visualización", type="primary", key="btn_mapa"):

            # ── Calcular matriz completa: comunas × franjas ────────────────
            filas_m = [fila_ocurrencia(com, fr, dia_m, mes_m, festivo_m, historial(com, fr))
                       for com in comunas_lista for fr in franjas_lista]
            probs_m = predecir_lote(art_occ, filas_m).reshape(len(comunas_lista), len(franjas_lista))
            df_matriz = pd.DataFrame(probs_m, index=comunas_lista, columns=franjas_lista)

            # ── 1. GRÁFICO DE BARRAS — riesgo promedio por franja ─────────
            st.divider()
            st.markdown("#### Riesgo promedio por franja horaria")
            avg_franja = df_matriz.mean(axis=0)
            fig_bar = go.Figure(go.Bar(
                x=avg_franja.index.tolist(),
                y=avg_franja.values.tolist(),
                marker_color=[COLORES[nivel_ocurrencia(v)] for v in avg_franja.values],
                text=[pct(v) for v in avg_franja.values],
                textposition="outside",
            ))
            for valor, nombre in [(UMB_MEDIA, "riesgo medio"), (UMB_ALTA, "riesgo alto")]:
                fig_bar.add_hline(y=valor, line_dash="dot", line_color="gray",
                                  annotation_text=nombre, annotation_position="top left")
            fig_bar.update_layout(
                height=300,
                margin=dict(t=20, b=20, l=20, r=20),
                yaxis=dict(tickformat=".0%", range=[0, max(avg_franja.max(), UMB_ALTA) * 1.4]),
                xaxis=dict(type="category", title="Franja horaria"),
                yaxis_title="Riesgo estimado",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_bar, width="stretch")

            # ── 2. MAPA — franja seleccionada ─────────────────────────────
            st.markdown(f"#### Mapa de la franja {texto_franja(franja_m)}")
            probs_franja = df_matriz[franja_m]
            m = folium.Map(location=[2.935, -75.282], zoom_start=13, tiles="OpenStreetMap")
            puntos = []
            hay_mort_alta = False
            for com, p in probs_franja.items():
                info = COMUNAS.get(str(com))
                if info is None:
                    continue
                nivel = nivel_ocurrencia(p)
                texto = f"{nombre_comuna(com)}: {pct(p)} · riesgo {ADJETIVO[nivel]}"
                detalle = f"<b>{nombre_comuna(com)}</b><br>Riesgo estimado: {pct(p)}<br>Riesgo {ADJETIVO[nivel]}"
                borde = {"color": "#34495e", "weight": 1}
                if HAY_PLAN:
                    nivel_m = nivel_mortalidad(mortalidad_contexto(com, franja_m, dia_m, mes_m, festivo_m), mes_m)
                    if nivel_m == "Alta":
                        hay_mort_alta = True
                        texto += " · señal de mortalidad alta"
                        detalle += "<br>Señal de mortalidad alta"
                        borde = {"color": "#7b241c", "weight": 2.5, "dash_array": "6 4"}
                    detalle += f"<br><i>{html.escape(accion(nivel, nivel_m))}</i>"
                for anillo in info["anillos"]:
                    puntos += anillo
                    folium.Polygon(
                        locations=anillo,
                        fill=True,
                        fill_color=COLORES[nivel],
                        fill_opacity=0.55,
                        tooltip=texto,
                        popup=folium.Popup(detalle, max_width=260),
                        **borde,
                    ).add_to(m)
                folium.Marker(
                    location=info["centro"],
                    icon=folium.DivIcon(html=f"<div style='font-size:12px;font-weight:700;color:#222'>{com}</div>"),
                ).add_to(m)

            # Puntos críticos: los tres con más siniestros en la franja, por comuna
            if ver_puntos:
                i_fr = FRANJAS.index(franja_m) if franja_m in FRANJAS else 0
                for com in probs_franja.index:
                    for pt in puntos_de(com, franja_m):
                        etiqueta = html.escape(pt["etiqueta"])
                        folium.CircleMarker(
                            location=[pt["lat"], pt["lon"]],
                            radius=6,
                            color="#1f2d3d",
                            weight=2,
                            fill=True,
                            fill_color="#ffffff",
                            fill_opacity=0.95,
                            tooltip=f"{etiqueta}: {pt['franjas'][i_fr]} en esta franja",
                            popup=folium.Popup(
                                f"<b>{etiqueta}</b><br>{pt['franjas'][i_fr]} siniestros con víctimas en esta franja"
                                f"<br>{pt['n']} en total · {pt['mortales']} mortales"
                                f"<br><a href='{enlace_ver(pt)}' target='_blank' rel='noopener'>Ver en Google Maps</a>"
                                f" · <a href='{enlace_ruta(pt)}' target='_blank' rel='noopener'>Cómo llegar</a>",
                                max_width=260,
                            ),
                        ).add_to(m)

            if puntos:
                lats = [q[0] for q in puntos]; lons = [q[1] for q in puntos]
                limites = [[min(lats), min(lons)], [max(lats), max(lons)]]
                m.fit_bounds(limites)
                # Vuelve a encuadrar cuando el marco ya tiene su tamaño final y cada vez que cambia de tamaño,
                # para que el mapa no abra alejado ni corrido si Leaflet calculó el zoom antes de tiempo.
                m.get_root().html.add_child(folium.Element(
                    "<script>window.addEventListener('load', function () {"
                    f"var mapa = {m.get_name()}, limites = {json.dumps(limites)};"
                    "var encuadrar = function () { mapa.invalidateSize(); mapa.fitBounds(limites); };"
                    "encuadrar(); window.addEventListener('resize', encuadrar);"
                    "});</script>"
                ))

            # Leyenda manual
            extra = ""
            if hay_mort_alta:
                extra += "<br><span style='color:#7b241c'>┅</span> Borde punteado: señal de mortalidad alta"
            if ver_puntos:
                extra += "<br>○ Punto crítico"
            legend_html = f"""
            <style>
              .leyenda {{position:fixed;bottom:30px;left:30px;background:white;padding:10px 14px;
                         border-radius:8px;border:1px solid #ccc;font-size:13px;z-index:1000;
                         line-height:1.8;color:#222}}
              @media (max-width: 500px) {{
                .leyenda {{bottom:24px;left:8px;padding:5px 8px;font-size:11px;line-height:1.45}}
              }}
            </style>
            <div class="leyenda">
              <b>Nivel de riesgo</b><br>
              <span style="color:{COLORES['Baja']}">●</span> Bajo (&lt;{pct(UMB_MEDIA)})<br>
              <span style="color:{COLORES['Media']}">●</span> Medio ({pct(UMB_MEDIA)} a {pct(UMB_ALTA)})<br>
              <span style="color:{COLORES['Alta']}">●</span> Alto (≥{pct(UMB_ALTA)}){extra}
            </div>"""
            m.get_root().html.add_child(folium.Element(legend_html))
            # Marco de altura fija desde el inicio: Leaflet encuadra la ciudad con el tamaño definitivo
            st.iframe(m.get_root().render(), height=470, alt="Mapa de riesgo por comuna")
            st.caption(f"Límites de las comunas: {DATOS['atribucion_mapa']}. "
                       "Toque una comuna para ver la acción recomendada." if HAY_PLAN
                       else f"Límites de las comunas: {DATOS['atribucion_mapa']}")
            if ver_puntos:
                st.caption(f"Puntos críticos: {DATOS.get('puntos_regla', '')}. Se muestran los tres con más "
                           "siniestros en la franja, por comuna. La ubicación es aproximada.")

            # ── 3. GRILLA DE CALOR — comunas × franjas ────────────────────
            st.divider()
            st.markdown("#### Riesgo de todas las comunas y franjas")

            codigos = {"Baja": 0, "Media": 1, "Alta": 2}
            z_vals  = [[codigos[nivel_ocurrencia(v)] for v in row] for row in df_matriz.values]
            texts   = [[pct(v) for v in row] for row in df_matriz.values]
            y_labels = [nombre_comuna(c) for c in df_matriz.index]

            fig_heat = go.Figure(go.Heatmap(
                z=z_vals,
                x=franjas_lista,
                y=y_labels,
                text=texts,
                texttemplate="%{text}",
                textfont=dict(size=12),
                colorscale=[
                    [0.0,   COLORES["Baja"]],  [0.333, COLORES["Baja"]],
                    [0.333, COLORES["Media"]], [0.667, COLORES["Media"]],
                    [0.667, COLORES["Alta"]],  [1.0,   COLORES["Alta"]],
                ],
                zmin=0,
                zmax=2,
                showscale=False,
                hovertemplate="%{y} · %{x}: %{text}<extra></extra>",
            ))
            fig_heat.update_layout(
                height=max(300, len(comunas_lista) * 38),
                margin=dict(t=10, b=10, l=150, r=20),
                xaxis=dict(type="category", title="Franja horaria"),
                yaxis=dict(title="", autorange="reversed"),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_heat, width="stretch")
            st.caption(REGLA_NIVELES)

# ═══════════════════════════════════════════════════════════════════════════════
# PLAN DEL TURNO
# ═══════════════════════════════════════════════════════════════════════════════
with tab_plan:
    st.subheader("Plan del turno")
    st.caption(
        "Ordena las comunas de una franja por su riesgo, recomienda la acción de cada una y reparte los "
        "recursos disponibles. Es una propuesta: el funcionario la revisa, la ajusta y decide."
    )

    if not HAY_PLAN:
        st.info("Para armar el plan hace falta un `datos_app.json` con las acciones y la mortalidad según el contexto.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            fecha_p = st.date_input("Fecha del turno", value=HOY, format="DD/MM/YYYY", key="p_fecha")
            franja_p = st.selectbox("Franja horaria", FRANJAS_MODELO, index=min(4, len(FRANJAS_MODELO) - 1), key="p_franja")
            festivo_p = st.checkbox("Día festivo", value=es_festivo(fecha_p), key=f"p_fest_{fecha_p}")
        with col2:
            agentes = int(st.number_input("Agentes disponibles", 0, 60, value=6, key="p_agentes"))
            unidades = int(st.number_input("Unidades móviles", 0, 20, value=2, key="p_unidades"))
            zonas = int(st.number_input("Zonas a priorizar", 1, 5, value=3, key="p_zonas"))
        dia_p = nombre_dia(fecha_p, CATS.get("dia_semana", DIAS_SEMANA))

        aviso_corte(fecha_p)

        filas_turno = turno(fecha_p, franja_p, festivo_p)
        prioridades = filas_turno[:zonas]
        rep_agentes = repartir(agentes, [r["p"] for r in prioridades])
        rep_unidades = repartir(unidades, [r["p"] for r in prioridades])
        i_fr = FRANJAS.index(franja_p) if franja_p in FRANJAS else 0

        st.divider()
        st.markdown(f"#### Prioridades: {dia_p} {fecha_p:%d/%m/%Y}, franja {franja_p}")

        lineas = ["VIALAB · Plan de operativo",
                  f"{dia_p} {fecha_p:%d/%m/%Y} · franja {franja_p} · {cantidad(agentes, 'agente', 'agentes')} · "
                  f"{cantidad(unidades, 'unidad móvil', 'unidades móviles')}", ""]
        for i, (r, n_ag, n_un) in enumerate(zip(prioridades, rep_agentes, rep_unidades), 1):
            nivel = r["nivel"]
            with st.container(border=True):
                etiquetas = f":{COLOR_ST[nivel]}[{ICONO[nivel]} Riesgo {ADJETIVO[nivel]} · {pct(r['p'])}]"
                if r["nivel_m"] == "Alta":
                    etiquetas += " · :red[Señal de mortalidad alta]"
                st.markdown(f"**{i}. {nombre_comuna(r['comuna'])}**  \n{etiquetas}")
                c1, c2, c3 = st.columns([1, 1, 3])
                c1.metric("Agentes", n_ag)
                c2.metric("Unidades", n_un)
                c3.markdown(f"**Acción recomendada**  \n{r['accion']}")
                if nivel == "Baja":
                    st.caption("Riesgo bajo: considere reasignar estos recursos a una zona de mayor riesgo.")
                pts = puntos_de(r["comuna"], franja_p)
                if pts:
                    with st.expander(f"Puntos críticos de la comuna ({len(pts)})"):
                        for pt in pts:
                            st.markdown(
                                f"- **{pt['etiqueta']}**: {pt['franjas'][i_fr]} en esta franja · {pt['n']} siniestros "
                                f"con víctimas en total · {pt['mortales']} mortales · "
                                f"[Ver en Google Maps]({enlace_ver(pt)}) · [Cómo llegar]({enlace_ruta(pt)})"
                            )
            lineas.append(f"{i}. {nombre_comuna(r['comuna'])}: riesgo {ADJETIVO[nivel]} ({pct(r['p'])})"
                          f"{', señal de mortalidad alta' if r['nivel_m'] == 'Alta' else ''}. "
                          f"{cantidad(n_ag, 'agente', 'agentes')} y {cantidad(n_un, 'unidad', 'unidades')}.")
            lineas.append(f"   Acción: {r['accion']}")
            for pt in pts:
                lineas.append(f"   Punto crítico: {pt['etiqueta']} ({enlace_ver(pt)})")
        lineas += ["", f"Historial de siniestros con víctimas al {CORTE:%d/%m/%Y}.",
                   "Propuesta generada con VIALAB. La decisión es del funcionario."]

        st.download_button("Descargar el plan (.txt)", "\n".join(lineas),
                           file_name=f"plan_vialab_{fecha_p.isoformat()}_{franja_p}.txt", mime="text/plain",
                           key="p_descargar")

        st.markdown("#### Todas las comunas en esta franja")
        st.dataframe(
            pd.DataFrame([{
                "Comuna": nombre_comuna(r["comuna"]),
                "Riesgo estimado": pct(r["p"]),
                "Nivel de riesgo": ADJETIVO[r["nivel"]].capitalize(),
                "Señal de mortalidad": r["nivel_m"],
                "Acción recomendada": r["accion"],
            } for r in filas_turno]),
            hide_index=True,
        )
        st.caption("Los agentes y las unidades se reparten entre las zonas priorizadas en proporción a su "
                   "riesgo estimado. " + REGLA_NIVELES)
        mes_p = f"{fecha_p.month:02d}"
        st.caption(
            "La señal de mortalidad orienta el tipo de acción, pero no cambia el reparto de recursos. Se activa "
            "cuando la probabilidad de que un siniestro con víctimas sea mortal está en el "
            f"{100 - PCTL['mortalidad_alta']} % más alto de su mes en {DATOS['umbrales'].get('anio_referencia', 2024)} "
            f"(en {MESES_NOMBRE[fecha_p.month - 1]}, desde el {pct(umbral_mortalidad(mes_p))})."
            if UMB_MORT_MES else
            "La señal de mortalidad orienta el tipo de acción, pero no cambia el reparto de recursos. Se activa "
            f"cuando la probabilidad de que un siniestro con víctimas sea mortal supera el {pct(UMB_MORT)}."
        )
        if sum(r["nivel_m"] == "Alta" for r in filas_turno) >= 0.8 * len(filas_turno):
            st.caption("En esta franja la señal sale en casi todas las comunas: en la madrugada y los fines de semana "
                       "los siniestros con víctimas tienen más probabilidad de ser mortales en toda la ciudad.")
        meses_alerta = [MESES_NOMBRE[int(x) - 1] for x in CTX.get("meses_alerta_frecuente", [])]
        if meses_alerta:
            st.caption(f"En {lista_es(meses_alerta)} la señal aparece en más de la mitad de las comunas y franjas, por "
                       "el efecto del mes.")

# ═══════════════════════════════════════════════════════════════════════════════
# CÓMO FUNCIONA
# ═══════════════════════════════════════════════════════════════════════════════
with tab_info:
    st.subheader("Cómo funciona VIALAB")
    TOP_ALTA, TOP_MEDIA = 100 - PCTL["ocurrencia_alta"], 100 - PCTL["ocurrencia_media"]
    ERR = (METRICAS or {}).get("errores")

    def etiqueta_comuna(cid: str) -> str:
        """«08» → «08 (Suroriental)»."""
        return f"{cid} ({COMUNAS[cid]['nombre']})" if cid in COMUNAS else cid

    # ── Nivel 1: para quien usa la herramienta ────────────────────────────────
    st.markdown(
        "#### Para qué sirve\n"
        "VIALAB ordena las comunas de Neiva según el riesgo de que ocurra al menos un siniestro con víctimas en cada "
        "franja de 4 horas. Con eso recomienda una acción para cada comuna y reparte los agentes y las unidades "
        "disponibles. Se usa antes de cada turno, no en tiempo real. La herramienta propone y el funcionario decide."
    )

    lectura = [
        f"{ICONO['Alta']} **Riesgo alto** ({pct(UMB_ALTA)} o más): la comuna está, en esa franja, entre el "
        f"{TOP_ALTA} % de comunas y horarios con más riesgo.",
        f"{ICONO['Media']} **Riesgo medio** ({pct(UMB_MEDIA)} a {pct(UMB_ALTA)}): entre el {TOP_ALTA} % y el "
        f"{TOP_MEDIA} % con más riesgo.",
        f"{ICONO['Baja']} **Riesgo bajo** (menos de {pct(UMB_MEDIA)}): el resto.",
        "**Riesgo estimado:** de cada 100 franjas con condiciones como esas, en cuántas se espera al menos un "
        f"siniestro con víctimas. El promedio de la ciudad es {pct(PREV)}, así que un {pct(UMB_ALTA)} ya es alto.",
    ]
    if HAY_PLAN:
        lectura += [
            "**Señal de mortalidad alta:** si ocurre un siniestro con víctimas, es más probable de lo normal para ese "
            "mes que sea mortal. Cambia el tipo de acción, no el número de agentes.",
            f"**Acción recomendada:** sale de una tabla de {len(ACCIONES)} acciones que combina el nivel de riesgo y "
            "la señal de mortalidad.",
        ]
    st.markdown("#### Cómo leer los resultados\n" + "\n".join(f"- {x}" for x in lectura))

    periodo = f" de {PROT['entrenamiento_final']}" if PROT.get("entrenamiento_final") else ""
    ia = [f"**El riesgo lo estima la IA.** Un modelo aprendió con los siniestros{periodo} cómo cambia el riesgo "
          "según la comuna, la franja, el día, el mes, los festivos y el historial reciente."]
    if HAY_PLAN:
        ia.append("**La señal de mortalidad, también.** Otro modelo estima, con la comuna, la franja, el día, el mes y "
                  "los festivos, qué tan probable es que un siniestro con víctimas sea mortal.")
    ia += [
        "**En la pestaña Severidad, otro modelo** analiza un siniestro que ya ocurrió con sus datos (clase de evento, "
        "actores, vehículos). Sirve para explicar y orientar la pedagogía, no para planear operativos.",
        "**No son IA** el historial que se muestra (un conteo de los registros)"
        + (", los puntos críticos" if PUNTOS else "")
        + " ni las reglas del equipo, que fijan los niveles de riesgo, la acción recomendada y el reparto de los "
        "recursos.",
    ]
    st.markdown("#### Qué hace la inteligencia artificial y qué no\n" + "\n".join(f"- {x}" for x in ia))

    if METRICAS:
        m25, m26 = METRICAS["ocurrencia"]["prueba_2025"], METRICAS["ocurrencia"]["fuera_2026"]
        s25, s26 = METRICAS["severidad"]["prueba_2025"], METRICAS["severidad"]["fuera_2026"]
        acierta = [
            "Si se atiende solo el 10 % de las comunas y horarios con más riesgo, ahí ocurrió el "
            f"**{pct(m25['recall_10'], 0)}** de los casos con víctimas de 2025 y el **{pct(m26['recall_10'], 0)}** "
            "de los de 2026. Al azar sería el 10 %; ordenando solo por el historial reciente, el "
            f"{pct(m25['recall_10_historial'], 0)} y el {pct(m26['recall_10_historial'], 0)}.",
            f"Las comunas y horarios en riesgo alto o medio son el {pct(m25['pct_celdas_alerta'], 0)} del total en "
            f"2025 y el {pct(m26['pct_celdas_alerta'], 0)} en 2026, y en ellos ocurrió el "
            f"{pct(m25['pct_victimas_en_alerta'], 0)} y el {pct(m26['pct_victimas_en_alerta'], 0)} de los casos con "
            "víctimas.",
        ]
        if ERR:
            prec, prev_ev = ERR["matriz_alerta"]["precision"], ERR["prevalencia"]
            acierta.append(
                "Un siniestro con víctimas en una comuna y una franja concretas es raro: pasa en "
                f"{uno_de_cada(prev_ev)} franjas. En las que VIALAB marca en riesgo alto o medio pasa en "
                f"{uno_de_cada(prec)}: {numero(prec / prev_ev)} veces más a menudo. Por eso sirve para ordenar "
                "prioridades, no para anunciar siniestros."
            )
        alerta_min, alerta_max = sorted([s25["pct_alerta"], s26["pct_alerta"]])
        acierta.append(
            f"En la pestaña Severidad, el modelo detectó el {pct(s25['sensibilidad'], 0)} de los siniestros mortales "
            f"de 2025 y el {pct(s26['sensibilidad'], 0)} de los de 2026. Para lograrlo marca entre el "
            f"{pct(alerta_min, 0)} y el {pct(alerta_max, 0)} de los siniestros con víctimas, y cerca de "
            f"{round(5 * (s25['precision'] + s26['precision']))} de cada 10 alertas corresponden a un siniestro mortal."
        )
        mvf = METRICAS["ocurrencia"].get("validacion_final") if VF else None
        svf = METRICAS["severidad"].get("validacion_final") if VF else None
        if mvf:
            acierta.append(
                f"En la validación final, con los datos del {VF}, que no se usaron para construir ni ajustar los "
                f"modelos ni los umbrales, el 10 % de comunas y horarios con más riesgo concentró el "
                f"{pct(mvf['recall_10'], 0)} de los casos con víctimas (historial: {pct(mvf['recall_10_historial'], 0)}) "
                f"y las franjas en riesgo alto o medio, el {pct(mvf['pct_victimas_en_alerta'], 0)}."
                + (f" En la pestaña Severidad, el modelo detectó {round(svf['sensibilidad'] * svf['positivos'])} de los "
                   f"{svf['positivos']} siniestros mortales; es una cifra provisional, porque las clínicas pueden "
                   "reportar fallecidos tarde." if svf else "")
            )
        st.markdown("#### Qué tan bien acierta\n" + "\n".join(f"- {x}" for x in acierta))
        if PROT:
            st.caption(f"Medido con los datos de {ANIO_1}, de {ANIO_2}" + (f" y del {VF}" if mvf else "")
                       + ", que los modelos no usaron para aprender.")

    fallas = []
    if ERR:
        casi_sin = [f for f in ERR["por_comuna"] if f["pct_alerta"] < 0.01]
        if casi_sin:
            casos_sin = sum(f["casos"] for f in casi_sin)
            cuales = (("las comunas " if len(casi_sin) > 1 else "la comuna ")
                      + lista_es([etiqueta_comuna(f["comuna"]) for f in casi_sin]))
            fallas.append(
                f"**Comunas que casi nunca prioriza.** En {cuales} casi nunca marca riesgo alto o medio, aunque allí "
                f"ocurrió el {pct(casos_sin / ERR['positivos'], 0)} de los casos con víctimas de 2025 y 2026. No "
                "conviene dejarlas sin presencia solo porque VIALAB no las priorice."
            )
        for f in ERR["por_comuna"]:
            if f["pct_alerta"] >= 0.01 and f["recall"] is not None and f["recall"] < 0.25:
                fallas.append(
                    f"**Poca detección en la comuna {etiqueta_comuna(f['comuna'])}.** Marca en riesgo alto o medio el "
                    f"{pct(f['pct_alerta'], 0)} de sus franjas, y en ellas ocurrieron {round(100 * f['recall'])} de "
                    "cada 100 de sus casos con víctimas."
                )
        franjas_med = [f for f in ERR["por_franja"] if f["recall"] is not None]
        if franjas_med:
            mejor = max(franjas_med, key=lambda f: f["recall"])
            bajas = ([f for f in franjas_med if f["recall"] < 0.5 * mejor["recall"]]
                     or [min(franjas_med, key=lambda f: f["recall"])])
            varias = len(bajas) > 1
            texto = (f"**Menos detección en {'las franjas' if varias else 'la franja'} "
                     f"{lista_es([texto_franja(f['franja']) for f in bajas])}.** VIALAB detecta ahí "
                     f"{lista_es([str(round(100 * f['recall'])) for f in bajas])} de cada 100 casos con víctimas"
                     + (", respectivamente" if varias else "")
                     + f"; en la {texto_franja(mejor['franja'])}, {round(100 * mejor['recall'])} de cada 100.")
            if HAY_PLAN and all(CTX["franja"].get(f["franja"], 0) > 0 for f in bajas):
                texto += (f" Además, en {'esas franjas' if varias else 'esa franja'} un siniestro con víctimas tiene "
                          "más probabilidad que el promedio de ser mortal.")
            fallas.append(texto)
    fallas += [
        "**Por comuna, no por cruce.** El riesgo es para toda la comuna: no dice en qué calle o cruce ubicarse."
        + (" Los puntos críticos orientan, pero su ubicación es aproximada." if PUNTOS else ""),
        "**No conoce el tráfico, el clima ni los operativos ya hechos.**",
        "**Puede haber subregistro.** No todos los siniestros se reportan, y los fallecidos que reportan las clínicas "
        "llegan sin los detalles del informe.",
    ]
    if HAY_PLAN:
        fallas.append("**La señal de mortalidad es una orientación.** Usa solo la comuna, la franja, el día, el mes y "
                      "los festivos, y anticipa poco qué siniestros serán mortales. Por eso orienta el tipo de acción, "
                      "pero no el reparto de recursos.")
    meses_info = [MESES_NOMBRE[int(x) - 1] for x in (CTX or {}).get("meses_alerta_frecuente", [])]
    if meses_info:
        fallas.append(f"**Señal de mortalidad frecuente en {lista_es(meses_info)}.** En esos meses aparece en más de "
                      "la mitad de las comunas y franjas, por el efecto del mes.")
    st.markdown("#### Dónde puede fallar\n" + "\n".join(f"- {x}" for x in fallas))

    st.markdown(
        "#### De dónde salen los datos\n"
        "- **Fuente:** informes de tránsito que consolida el Observatorio de la Secretaría de Movilidad de Neiva.\n"
        "- **Solo siniestros con víctimas**, con al menos una persona herida o fallecida. Desde 2022 los choques "
        "simples ya no exigen informe, así que no son comparables en el tiempo y no se usan.\n"
        f"- **Corte:** los registros llegan hasta el **{CORTE:%d/%m/%Y}**. Se actualizan cada vez que el Observatorio "
        f"entrega un corte nuevo; si la fecha del turno está a más de {DIAS_AVISO} días del corte, la app lo avisa.\n"
        "- **Historial reciente:** siniestros con víctimas de los últimos 90 días en la comuna y la franja, y de los "
        "últimos 90 y 365 días en la comuna."
    )

    glosario = [
        ("Comuna", f"cada una de las {len(COMUNAS)} comunas urbanas de Neiva."),
        ("Franja", f"bloque de 4 horas del día; hay {len(FRANJAS)} franjas por día."),
        ("Siniestro con víctimas", "siniestro de tránsito con al menos una persona herida o fallecida."),
        ("Riesgo estimado", "de cada 100 franjas con condiciones como esas, en cuántas se espera al menos un "
                            "siniestro con víctimas."),
        ("Nivel de riesgo", "alto, medio o bajo, según el riesgo estimado."),
    ]
    if HAY_PLAN:
        glosario += [
            ("Señal de mortalidad", "indica si un siniestro con víctimas en esa comuna y franja tiene más "
                                    "probabilidad de lo normal de ser mortal."),
            ("Acción recomendada", "lo que se sugiere hacer en la zona según el nivel de riesgo y la señal de "
                                   "mortalidad."),
        ]
    glosario.append(("Corte de datos", "fecha hasta la que llegan los registros del Observatorio que usa la app."))
    st.markdown("#### Glosario\n" + "\n".join(f"- **{a}:** {b}" for a, b in glosario))

    # ── Nivel 2: ficha técnica, para la evaluación del proyecto ───────────────
    if METRICAS and FICHA and ERR:
        with st.expander("Ficha técnica: evaluación, errores y elección del modelo"):
            anio_ref = DATOS["umbrales"].get("anio_referencia", "")
            aprobados = DATOS["umbrales"].get("aprobados")
            pl = PROT["pliegues"]
            cv = "; ".join(f"{p['nombre']} entrena con {p['entrena']} y valida {p['valida']}" for p in pl)
            st.markdown(
                "##### Protocolo de evaluación\n"
                f"- **Partición en el tiempo:** entrenamiento con {PROT['entrenamiento_final']}, prueba con "
                f"{ANIO_1} y validación fuera de tiempo con {ANIO_2}"
                + (f"; validación final con los datos del {VF}, evaluada una sola vez con los modelos y los umbrales "
                   "congelados" if VF else "")
                + ".\n"
                f"- **Hiperparámetros:** validación cruzada temporal de {len(pl)} pliegues ({cv}).\n"
                f"- **Comparación de modelos:** bootstrap pareado de {miles(PROT['replicas_bootstrap'])} réplicas. Si "
                "el intervalo del 95 % de la diferencia incluye el cero, no hay una diferencia clara.\n"
                f"- **Umbrales:** riesgo alto y medio son los percentiles {PCTL['ocurrencia_alta']} y "
                f"{PCTL['ocurrencia_media']} del riesgo estimado en {anio_ref}; la señal de mortalidad, el percentil "
                f"{PCTL['mortalidad_alta']} de cada mes de {anio_ref}."
                + (f" Los aprobó el equipo el {date.fromisoformat(aprobados):%d/%m/%Y}." if aprobados else "")
            )

            mods = METRICAS.get("modelos", {})
            c_occ = (mods.get("ocurrencia_params") or {}).get("C")
            prf = lambda m: f"{pct(m['precision'])} / {pct(m['recall'])} / {numero(m['f1'], 3)}"
            per = [(ANIO_1, m25), (ANIO_2, m26)] + ([(f"Validación final ({VF})", mvf)] if mvf else [])
            indicadores = [
                ("Comunas × franjas × días evaluados", lambda m: miles(m["n"])),
                ("Con al menos un siniestro con víctimas", lambda m: f"{miles(m['positivos'])} ({pct(m['prevalencia'])})"),
                ("ROC-AUC", lambda m: numero(m["roc_auc"], 3)),
                ("AUC-PR (veces el azar)", lambda m: f"{numero(m['auc_pr'], 4)} ({numero(m['auc_pr_sobre_azar'])})"),
                ("Captura con el 10 % y el 30 % de mayor riesgo", lambda m: f"{pct(m['recall_10'])} y {pct(m['recall_30'])}"),
                ("Lo mismo ordenando por el historial de 90 días",
                 lambda m: f"{pct(m['recall_10_historial'])} y {pct(m['recall_30_historial'])}"),
                ("Razón de calibración (riesgo promedio / frecuencia real)", lambda m: numero(m["razon_calibracion"], 2)),
                ("Riesgo alto o medio: celdas marcadas", lambda m: pct(m["matriz_alerta"]["pct_marcadas"])),
                ("Riesgo alto o medio: Precision / Recall / F1", lambda m: prf(m["matriz_alerta"])),
                ("Riesgo alto: Precision / Recall / F1", lambda m: prf(m["matriz_alta"])),
                ("Celdas con un siniestro mortal que quedan en riesgo alto o medio",
                 lambda m: pct(m["pct_mortales_en_alerta"])),
            ]
            filas = [(nombre, *(f(m) for _, m in per)) for nombre, f in indicadores]
            st.markdown(
                "##### Modelo de ocurrencia que usa la app\n"
                + tabla_md(["Indicador"] + [a for a, _ in per], filas)
            )
            st.caption(
                f"{art_occ['modelo']}" + (f" con C = {numero_corto(c_occ)}" if c_occ is not None else "")
                + ". Cada celda es una comuna en una franja de un día. El umbral de operación es el riesgo alto o "
                "medio: con él se miden Precision, Recall y F1. Matriz de confusión de 2025 y 2026 juntos: "
                f"{miles(ERR['matriz_alerta']['vp'])} verdaderos positivos, {miles(ERR['matriz_alerta']['fp'])} falsos "
                f"positivos, {miles(ERR['matriz_alerta']['fn'])} falsos negativos y {miles(ERR['matriz_alerta']['vn'])} "
                "verdaderos negativos."
            )

            st.markdown("##### Errores por comuna y por franja (2025 y 2026 juntos)")
            st.markdown(tabla_md(
                ["Comuna", "Celdas con víctimas", "Franjas en alerta", "Detectadas", "Sin alerta"],
                [(nombre_comuna(f["comuna"]), f["casos"], pct(f["pct_alerta"]),
                  f"{f['detectados']} ({pct(f['recall'] or 0, 0)})", f["sin_alerta"]) for f in ERR["por_comuna"]]
            ))
            st.markdown(tabla_md(
                ["Franja", "Celdas con víctimas", "Comunas en alerta", "Detectadas", "Sin alerta"],
                [(f["franja"], f["casos"], pct(f["pct_alerta"]), f"{f['detectados']} ({pct(f['recall'] or 0, 0)})",
                  f["sin_alerta"]) for f in ERR["por_franja"]]
            ))
            st.caption("Detectadas: celdas con víctimas que estaban marcadas en riesgo alto o medio; el porcentaje es "
                       "el Recall de cada grupo. Sin alerta: falsos negativos.")

            sel = FICHA["seleccion"]
            criterios = lambda f: (f"{f['obligatorios']} obligatorios; {f['deseables']} deseables"
                                   if f["obligatorios"] else "No aplica")
            par = lambda v, d=4: f"{numero(v[0], d)} / {numero(v[1], d)}"
            st.markdown(
                "##### Cómo se eligió el modelo\n"
                "Comparación de la validación de modelos, con la versión de referencia de cada uno. Las cifras son "
                f"de {ANIO_1} / {ANIO_2_CORTO}.\n\n"
                + tabla_md(
                    ["Ocurrencia", "AUC-PR", "Captura con el 10 %", "Sobreajuste", "Criterios cumplidos", "Decisión"],
                    [(f["modelo"], par(f["auc_pr"]), f"{pct(f['recall_10'][0], 0)} / {pct(f['recall_10'][1], 0)}",
                      numero(f["sobreajuste"], 2), criterios(f), f["decision"]) for f in sel["ocurrencia"]]
                )
            )
            candidatos = [f for f in sel["ocurrencia"] if f["obligatorios"]]
            ref = next(f for f in candidatos if f["referencia"])
            otros = [f for f in candidatos if not f["referencia"]]
            cuenta = lambda t: int(str(t).split()[0])
            puntos_sel = []
            if otros and all(f["ic_delta_auc_pr"] and f["ic_delta_auc_pr"][0] < 0 < f["ic_delta_auc_pr"][1]
                             for f in otros):
                ic_txt = "; ".join(f"{f['modelo']}: [{con_signo(f['ic_delta_auc_pr'][0])}; "
                                   f"{con_signo(f['ic_delta_auc_pr'][1])}]" for f in otros)
                puntos_sel.append(f"Ningún modelo supera con claridad a la {ref['modelo'].lower()}: el intervalo del "
                                  f"95 % de la diferencia de AUC-PR incluye el cero ({ic_txt}).")
            ventajas = []
            if otros and all(cuenta(ref["deseables"]) > cuenta(f["deseables"]) for f in otros):
                ventajas.append(f"cumple más criterios deseables ({ref['deseables']}, frente a "
                                + lista_es(sorted({f["deseables"] for f in otros})) + ")")
            if otros and all(ref["sobreajuste"] < f["sobreajuste"] for f in otros):
                ventajas.append(f"se sobreajusta menos ({numero(ref['sobreajuste'], 2)}, frente a "
                                + lista_es([numero(f["sobreajuste"], 2) for f in otros]) + ")")
            if otros and all(f["tamano_kb"] and ref["tamano_kb"] < f["tamano_kb"] for f in otros):
                ventajas.append(f"es el más liviano ({miles(round(ref['tamano_kb']))} KB, frente a "
                                + lista_es([f"{miles(round(f['tamano_kb']))} KB" for f in otros]) + ")")
            ventajas.append("cada predicción se explica con sus coeficientes")
            puntos_sel.append(f"Se eligió la {ref['modelo'].lower()} porque {lista_es(ventajas)}.")
            fd = next((v for v in FICHA["variables_no_incluidas"] if v.get("en_la_app")), None)
            if fd:
                puntos_sel.append(
                    "La app usa una variante de la regresión logística que agrega la combinación de franja y día"
                    + (f", con C = {numero_corto(c_occ)}" if c_occ is not None else "")
                    + f". Rinde igual que la de referencia: la diferencia de AUC-PR está entre {con_signo(fd['ic'][0])} "
                    f"y {con_signo(fd['ic'][1])}."
                )
            puntos_sel.append("Sobreajuste: AUC-PR en el entrenamiento dividida por la AUC-PR media en la validación "
                              "cruzada.")
            st.markdown("\n".join(f"- {x}" for x in puntos_sel))

            st.markdown(tabla_md(
                ["Severidad", "ROC-AUC", "Detecta mortales", "ROC-AUC con y sin clínicos", "Criterios cumplidos",
                 "Decisión"],
                [(f["modelo"], par(f["roc_auc"], 3),
                  f"{pct(f['sensibilidad'][0], 0)} / {pct(f['sensibilidad'][1], 0)}",
                  f"{numero(f['roc_con_clinicos'], 2)} y {numero(f['roc_sin_clinicos'], 2)}", criterios(f),
                  f["decision"]) for f in sel["mortalidad"]]
            ))
            ref_m = next(f for f in sel["mortalidad"] if f["referencia"])
            for f in (f for f in sel["mortalidad"] if f["pasa"] is False):
                comparacion = "por debajo de" if f["roc_sin_clinicos"] < ref_m["roc_sin_clinicos"] else "al nivel de"
                st.markdown(
                    f"- El {f['modelo']} no pasa: cumple {f['obligatorios']} criterios obligatorios. Su ventaja depende "
                    "de los fallecidos que reportan las clínicas: sin esos registros su ROC-AUC baja de "
                    f"{numero(f['roc_con_clinicos'], 2)} a {numero(f['roc_sin_clinicos'], 2)}, {comparacion} la "
                    f"{ref_m['modelo'].lower()} ({numero(ref_m['roc_sin_clinicos'], 2)})."
                )

            c_sev = (mods.get("severidad_params") or {}).get("C")
            lo, hi = FICHA.get("calibracion_aceptable", [0.8, 1.25])
            hip = []
            bus = FICHA.get("busqueda_c_app", [])
            if bus and c_occ is not None:
                mejores = sorted((b["auc_pr_cv"] for b in bus), reverse=True)
                hip.append(
                    f"**Ocurrencia:** C = {numero_corto(c_occ)}. AUC-PR media en la validación cruzada según C: "
                    + "; ".join(f"C = {numero_corto(b['C'])}: {numero(b['auc_pr_cv'], 4)}" for b in bus) + "."
                    + (" Los mejores valores quedan prácticamente empatados."
                       if len(mejores) > 1 and mejores[0] - mejores[1] < 5e-4 else "")
                )
            razones = (m25["razon_calibracion"], m26["razon_calibracion"])
            hip.append(
                f"**Calibración de la ocurrencia:** el riesgo estimado promedio es {numero(razones[0], 2)} y "
                f"{numero(razones[1], 2)} veces la frecuencia real en 2025 y 2026 (el criterio pide entre "
                f"{numero_corto(lo)} y {numero_corto(hi)})."
                + (" Por eso el porcentaje se puede leer como una frecuencia esperada."
                   if all(lo <= x <= hi for x in razones) else "")
            )
            recal = {x["metodo"]: x["razon"] for x in FICHA.get("recalibracion_severidad", [])}
            texto_sev = (f"**Severidad:** {art_sev['modelo'].lower()}"
                         + (f", C = {numero_corto(c_sev)}" if c_sev is not None else "")
                         + f", alerta desde un puntaje de {numero(s25['umbral'], 2)}. Los pesos hacen que el puntaje "
                         f"promedio sea {numero(s25['razon_calibracion'])} y {numero(s26['razon_calibracion'])} veces la "
                         "frecuencia real: sirve como alerta, no como probabilidad.")
            if "Platt" in recal:
                fuera = [anio for anio, x in zip(("2025", "2026"), recal["Platt"]) if not lo <= x <= hi]
                texto_sev += (f" Con la recalibración de Platt la razón queda en {numero(recal['Platt'][0], 2)} y "
                              f"{numero(recal['Platt'][1], 2)}"
                              + (f" (fuera del rango en {lista_es(fuera)})" if fuera else "")
                              + "; todavía no se aplica en la app.")
            hip.append(texto_sev)
            st.markdown("##### Hiperparámetros y calibración\n" + "\n".join(f"- {x}" for x in hip))

            variables = FICHA["variables_no_incluidas"]
            st.markdown(
                "##### Variables adicionales que se probaron\n"
                + tabla_md(
                    ["Variable", f"Cambio en AUC-PR ({ANIO_1} / {ANIO_2_CORTO})", "Intervalo del 95 %", "Resultado"],
                    [(v["variable"] + (" (la usa la app)" if v.get("en_la_app") else ""),
                      f"{con_signo(v['delta_auc_pr'][0])} / {con_signo(v['delta_auc_pr'][1])}",
                      f"[{con_signo(v['ic'][0])}; {con_signo(v['ic'][1])}]", v["resultado"]) for v in variables]
                )
            )
            if all(v["ic"][0] < 0 < v["ic"][1] for v in variables):
                st.caption("Ninguna mejora la predicción de forma clara: en todas, el intervalo incluye el cero.")

            filas_s = [
                ("Siniestros con víctimas evaluados", miles(s25["n"]), miles(s26["n"])),
                ("Mortales", f"{s25['positivos']} ({pct(s25['prevalencia'])})",
                 f"{s26['positivos']} ({pct(s26['prevalencia'])})"),
                ("ROC-AUC", numero(s25["roc_auc"], 3), numero(s26["roc_auc"], 3)),
                ("AUC-PR", numero(s25["auc_pr"], 3), numero(s26["auc_pr"], 3)),
                ("Precision / Recall / F1",
                 f"{pct(s25['precision'])} / {pct(s25['sensibilidad'])} / {numero(s25['f1'], 3)}",
                 f"{pct(s26['precision'])} / {pct(s26['sensibilidad'])} / {numero(s26['f1'], 3)}"),
                ("Especificidad", pct(s25["especificidad"]), pct(s26["especificidad"])),
                ("Siniestros marcados en alerta", pct(s25["pct_alerta"]), pct(s26["pct_alerta"])),
            ]
            st.markdown("##### Modelo de la pestaña Severidad\n" + tabla_md(["Indicador", ANIO_1, ANIO_2], filas_s))

            st.caption(
                f"Métricas de la app medidas el {date.fromisoformat(METRICAS['medido']):%d/%m/%Y}"
                + (f" con scikit-learn {METRICAS['scikit_learn']}" if METRICAS.get("scikit_learn") else "")
                + f". Comparación de modelos y variables: validación del {date.fromisoformat(PROT['validado']):%d/%m/%Y}."
            )

    st.caption(
        f"Modelo de ocurrencia: {art_occ['modelo']}. Modelo de severidad: {art_sev['modelo']}. "
        f"Datos generados el {date.fromisoformat(DATOS['generado']):%d/%m/%Y}. "
        "Proyecto VIALAB, Especialización en Inteligencia Artificial, Pontificia Universidad Javeriana."
    )
