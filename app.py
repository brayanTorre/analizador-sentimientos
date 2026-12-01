
import streamlit as st
import joblib
import re
from pathlib import Path
from deep_translator import MyMemoryTranslator

# Configuración de la aplicación
st.set_page_config(
    page_title="Analizador de Sentimientos",
    page_icon="🤖",
    layout="centered"
)

# Cargar el modelo entrenado
@st.cache_resource
def cargar_modelo():
    ruta = Path(__file__).parent
    return joblib.load(
        ruta / "modelo_sentimientos.joblib"
    )

try:
    modelo = cargar_modelo()
except Exception as error:
    st.error(f"Error al cargar el modelo: {error}")
    st.stop()

# Traducir del español al inglés
@st.cache_data(show_spinner=False)
def traducir_texto(texto):
    return MyMemoryTranslator(
        source="es-ES",
        target="en-GB"
    ).translate(texto)

# Limpiar el texto
def limpiar_texto(texto):
    texto = texto.lower()
    texto = re.sub(r"<[^>]+>", " ", texto)
    texto = re.sub(r"[^\w\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()

# Encabezado
st.title("🤖 Analizador de Sentimientos")

st.write(
    "Escribe una reseña o comentario para identificar "
    "si es positivo, negativo o neutral."
)

st.divider()

# Cuadro de texto
comentario = st.text_area(
    "Escribe tu comentario:",
    placeholder="Ejemplo: El producto es excelente",
    height=150,
    max_chars=400
)

# Botón de análisis
if st.button(
    "Analizar Sentimiento",
    type="primary",
    use_container_width=True
):

    if not comentario.strip():
        st.warning("Por favor, escribe un comentario.")

    else:
        try:
            with st.spinner("Analizando comentario..."):

                traduccion = traducir_texto(comentario)

                if not traduccion:
                    raise ValueError("No se obtuvo una traducción.")

                texto = limpiar_texto(traduccion)

                sentimiento = modelo.predict([texto])[0]

                probabilidades = modelo.predict_proba(
                    [texto]
                )[0]

                confianza = float(probabilidades.max())

            st.subheader("Resultado del análisis")

            if sentimiento == "Positivo":
                st.success("😊 Sentimiento: Positivo")

            elif sentimiento == "Negativo":
                st.error("😞 Sentimiento: Negativo")

            else:
                st.warning("😐 Sentimiento: Neutral")

            st.metric(
                "Confianza del modelo",
                f"{confianza * 100:.2f}%"
            )

            st.progress(confianza)

            with st.expander("Ver detalles del análisis"):

                st.write("Traducción:", traduccion)

                for clase, probabilidad in zip(
                    modelo.classes_,
                    probabilidades
                ):
                    st.write(
                        f"{clase}: "
                        f"{probabilidad * 100:.2f}%"
                    )

        except Exception as error:
            st.error(
                f"No se pudo analizar el comentario: {error}"
            )

st.divider()

st.caption("Proyecto de Computación en la Nube")

st.caption(
    "Desarrollado con Python, Scikit-Learn y Streamlit"
)
