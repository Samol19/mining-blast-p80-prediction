import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os
import random

st.set_page_config(
    page_title="Predicción P80 | Minería ",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS Minimalistas
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .block-container {padding-top: 1rem; padding-bottom: 0rem;}
    div[data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 600;
        color: #2c3e50;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# RUTAS 
MODEL_PATH = 'models/modelo_p80_final.pkl'
COLS_PATH = 'models/columnas_modelo.pkl'

# DATOS DE EJEMPLO (HARDCODED) 
# Estos son los 6 registros exactos proporcionados
datos_ejemplo = [
    {
        "Factor de Potencia (Kg/Ton)": 0.618, "Tipo Roca": 0, "Densidad Material": 2.51, "Toneladas Rotas": 2684898,
        "Factor de Carga": 1.55, "Nro Taladros": 283, "Explosivo Usado": 237108.5, "Tipo de carga": 0,
        "Burden": 5.7, "Espaciamiento": 6.5, "P80_Ref": 6.89
    },
    {
        "Factor de Potencia (Kg/Ton)": 0.578, "Tipo Roca": 1, "Densidad Material": 2.70, "Toneladas Rotas": 1676822,
        "Factor de Carga": 1.56, "Nro Taladros": 149, "Explosivo Usado": 121193.3, "Tipo de carga": 1,
        "Burden": 5.7, "Espaciamiento": 6.5, "P80_Ref": 7.19
    },
    {
        "Factor de Potencia (Kg/Ton)": 0.355, "Tipo Roca": 2, "Densidad Material": 2.71, "Toneladas Rotas": 382288,
        "Factor de Carga": 0.96, "Nro Taladros": 193, "Explosivo Usado": 136012.7, "Tipo de carga": 1,
        "Burden": 6.5, "Espaciamiento": 7.5, "P80_Ref": 6.58
    },
    {
        "Factor de Potencia (Kg/Ton)": 0.625, "Tipo Roca": 0, "Densidad Material": 2.70, "Toneladas Rotas": 3071731,
        "Factor de Carga": 1.69, "Nro Taladros": 269, "Explosivo Usado": 240218.8, "Tipo de carga": 0,
        "Burden": 5.7, "Espaciamiento": 6.5, "P80_Ref": 6.40
    },
    {
        "Factor de Potencia (Kg/Ton)": 0.662, "Tipo Roca": 0, "Densidad Material": 2.69, "Toneladas Rotas": 4686862,
        "Factor de Carga": 1.78, "Nro Taladros": 252, "Explosivo Usado": 238853.2, "Tipo de carga": 0,
        "Burden": 5.7, "Espaciamiento": 6.5, "P80_Ref": 6.14
    },
    {
        "Factor de Potencia (Kg/Ton)": 0.589, "Tipo Roca": 0, "Densidad Material": 2.69, "Toneladas Rotas": 658272,
        "Factor de Carga": 1.58, "Nro Taladros": 159, "Explosivo Usado": 129455.6, "Tipo de carga": 0,
        "Burden": 5.7, "Espaciamiento": 6.5, "P80_Ref": 6.75
    },
    {
        "Factor de Potencia (Kg/Ton)": 0.533, "Tipo Roca": 3, "Densidad Material": 2.70, "Toneladas Rotas": 2248464,
        "Factor de Carga": 1.44, "Nro Taladros": 143, "Explosivo Usado": 108936.0, "Tipo de carga": 0,
        "Burden": 5.7, "Espaciamiento": 6.5, "P80_Ref": 1.94
    }
]

# INICIALIZACIÓN DE SESSION STATE 
# Valores por defecto para que no falle al iniciar
defaults = datos_ejemplo[0]

if 'burden' not in st.session_state: st.session_state['burden'] = defaults['Burden']
if 'espaciamiento' not in st.session_state: st.session_state['espaciamiento'] = defaults['Espaciamiento']
if 'taladros' not in st.session_state: st.session_state['taladros'] = int(defaults['Nro Taladros'])
if 'factor_potencia' not in st.session_state: st.session_state['factor_potencia'] = defaults['Factor de Potencia (Kg/Ton)']
if 'factor_carga' not in st.session_state: st.session_state['factor_carga'] = defaults['Factor de Carga']
if 'densidad' not in st.session_state: st.session_state['densidad'] = defaults['Densidad Material']
if 'explosivo' not in st.session_state: st.session_state['explosivo'] = defaults['Explosivo Usado']
if 'toneladas' not in st.session_state: st.session_state['toneladas'] = defaults['Toneladas Rotas']
if 'tipo_roca' not in st.session_state: st.session_state['tipo_roca'] = int(defaults['Tipo Roca'])
if 'tipo_carga' not in st.session_state: st.session_state['tipo_carga'] = int(defaults['Tipo de carga'])

# FUNCIÓN PARA CARGAR ALEATORIO
def cargar_aleatorio():
    """Selecciona una fila al azar y actualiza los inputs"""
    row = random.choice(datos_ejemplo)
    st.session_state['burden'] = row['Burden']
    st.session_state['espaciamiento'] = row['Espaciamiento']
    st.session_state['taladros'] = int(row['Nro Taladros'])
    st.session_state['factor_potencia'] = row['Factor de Potencia (Kg/Ton)']
    st.session_state['factor_carga'] = row['Factor de Carga']
    st.session_state['densidad'] = row['Densidad Material']
    st.session_state['explosivo'] = row['Explosivo Usado']
    st.session_state['toneladas'] = row['Toneladas Rotas']
    st.session_state['tipo_roca'] = int(row['Tipo Roca'])
    st.session_state['tipo_carga'] = int(row['Tipo de carga'])
    # Opcional: Mostrar un mensaje temporal
    st.toast('Datos cargados correctamente')

# CARGA DE MODELO 
@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(COLS_PATH):
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(COLS_PATH)

model, model_cols = load_artifacts()

if model is None:
    st.error("Error: No se encontraron los archivos del modelo (models/).")
    st.stop()

#  SIDEBAR (INPUTS) 
st.sidebar.title("Parámetros")

# Botón Aleatorio
st.sidebar.button("Registro aleatorio", on_click=cargar_aleatorio, type="primary")
st.sidebar.markdown("---")

def get_user_input():
    inputs = {}
    
    with st.sidebar.expander("Diseño de Malla", expanded=True):
        inputs['Burden'] = st.slider("Burden (m)", 1.0, 10.0, key='burden')
        inputs['Espaciamiento'] = st.slider("Espaciamiento (m)", 1.0, 12.0, key='espaciamiento')
        inputs['Nro Taladros'] = st.number_input("Nro Taladros", 10, 1000, key='taladros')

    with st.sidebar.expander("Explosivos y Carga", expanded=True):
        inputs['Factor de Potencia (Kg/Ton)'] = st.slider("Factor de Potencia", 0.1, 2.0, key='factor_potencia')
        inputs['Factor de Carga'] = st.number_input("Factor de Carga", 0.1, 5.0, key='factor_carga')
        inputs['Densidad Material'] = st.number_input("Densidad Material", 1.0, 5.0, key='densidad')
        inputs['Explosivo Usado'] = st.number_input("Explosivo Total (Kg)", 0.0, 1000000.0, key='explosivo')
    
    with st.sidebar.expander("Geología", expanded=False):
        inputs['Toneladas Rotas'] = st.number_input("Toneladas Rotas", 1000.0, 10000000.0, key='toneladas')
        st.markdown("**Códigos ID (Label Encoded):**")
        inputs['Tipo Roca'] = st.number_input("Tipo Roca (ID)", 0, 10, key='tipo_roca')
        inputs['Tipo de carga'] = st.number_input("Tipo de Carga (ID)", 0, 10, key='tipo_carga')

    # Relleno de columnas faltantes con 0 para que el modelo no falle
    data = {col: inputs.get(col, 0) for col in model_cols}
    return pd.DataFrame(data, index=[0])[model_cols]

input_df = get_user_input()

# MAIN PANEL
st.title("Predicción de Fragmentación (P80)")
st.markdown("Sistema de estimación basado en Random Forest.")
st.markdown("---")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Resultado")
    if st.button("CALCULAR P80"):
        try:
            prediction = model.predict(input_df)[0]
            st.success("Cálculo finalizado")
            st.metric("P80 Estimado", f"{prediction:.2f} mm")
            
            # Barra de progreso visual (Simulada para UI)
            st.progress(min(int(prediction*10), 100))
            
        except Exception as e:
            st.error(f"Error: {e}")

with col2:
    st.subheader("Datos de Entrada")
    st.info("Revisar parámetros antes de calcular.")
    # Transponer para mejor visualización
    st.dataframe(input_df.T.rename(columns={0: 'Valor'}), height=350, use_container_width=True)