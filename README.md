# Análisis Clínico con Framework PACE

## Descripción

Aplicación web de análisis clínico basada en Python y Streamlit, guiada por el framework de Google PACE (Planificar, Analizar, Construir, Ejecutar). Permite cargar datos clínicos en múltiples formatos y realizar un análisis completo con árboles de decisión, bosques aleatorios, GBM y XGBoost, incluyendo ajuste de hiperparámetros, técnica del codo y análisis de rendimiento de modelos.

## Requisitos

- Python 3.9 o superior
- Pip

## Instalación

```bash
pip install -r requirements.txt
```

## Ejecución

```bash
streamlit run app.py
```

## Pasos PACE

### 1. Plan — Planificación
Carga tus datos clínicos (CSV, Excel, TXT o PDF), revisa la calidad de los datos, selecciona la variable objetivo y las características, y define el tipo de problema (clasificación o regresión).

### 2. Análisis — Análisis Exploratorio de Datos
Explora la distribución de variables, correlaciones, valores faltantes, balance de clases y detección de columnas clínicas relevantes (valores de laboratorio, signos vitales, códigos diagnósticos).

### 3. Construir — Construcción de Modelos
Entrena y compara múltiples modelos (Árbol de Decisión, Bosque Aleatorio, GBM, XGBoost, Línea Base). Aplica la técnica del codo para seleccionar el número óptimo de estimadores. Visualiza la importancia de características y la matriz de confusión.

### 4. Ejecutar — Ejecución y Resultados
Revisa el reporte completo del mejor modelo, analiza valores SHAP para interpretabilidad, recibe recomendaciones clínicas y descarga el modelo o el reporte en HTML.

## Aviso Legal

Esta aplicación es de uso exclusivo para fines educativos y de investigación. Los resultados generados no reemplazan el criterio ni el diagnóstico de un profesional médico calificado. Siempre consulte a un especialista de la salud para decisiones clínicas.
