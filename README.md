<div align="center">

<!-- HERO BANNER -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0a0e1a,50:00d4ff,100:7c3aed&height=200&section=header&text=PACE%20Clinical%20Analysis&fontSize=42&fontColor=ffffff&fontAlignY=38&desc=Machine%20Learning%20para%20Análisis%20Clínico&descAlignY=58&descSize=18&animation=fadeIn" width="100%"/>

<!-- BADGES ROW 1 -->
[![Python](https://img.shields.io/badge/Python-3.9%2B-00d4ff?style=for-the-badge&logo=python&logoColor=white&labelColor=0a0e1a)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white&labelColor=0a0e1a)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-00ff88?style=for-the-badge&logo=xgboost&logoColor=white&labelColor=0a0e1a)](https://xgboost.readthedocs.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-f7931e?style=for-the-badge&logo=scikit-learn&logoColor=white&labelColor=0a0e1a)](https://scikit-learn.org)

<!-- BADGES ROW 2 -->
[![Live App](https://img.shields.io/badge/🚀%20LIVE%20APP-Streamlit%20Cloud-00d4ff?style=for-the-badge&labelColor=0a0e1a)](https://arboldedecision-sfvyt5dicntzdf6miuw23w.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-AngelTroncoso-7c3aed?style=for-the-badge&logo=github&logoColor=white&labelColor=0a0e1a)](https://github.com/AngelTroncoso/arboldedecision)
[![License](https://img.shields.io/badge/License-MIT-00ff88?style=for-the-badge&labelColor=0a0e1a)](LICENSE)
[![PACE](https://img.shields.io/badge/Framework-Google%20PACE-ff6b35?style=for-the-badge&labelColor=0a0e1a)](https://grow.google/certificates/)

</div>

---

<div align="center">

```
╔══════════════════════════════════════════════════════════════╗
║  🔬 PLAN  →  📊 ANÁLISIS  →  🤖 CONSTRUIR  →  🚀 EJECUTAR  ║
╚══════════════════════════════════════════════════════════════╝
```

**Plataforma de análisis clínico guiada por IA con modelos de Machine Learning,**  
**visualizaciones 3D interactivas y reportes exportables.**

</div>

---

## ✨ Características

<table>
<tr>
<td width="50%">

### 🎯 Modelos ML
- 🌳 **Árbol de Decisión** — visualización interactiva Plotly
- 🌲 **Random Forest** — importancia de características
- ⚡ **Gradient Boosting (GBM)** — curvas de aprendizaje
- 🚀 **XGBoost** — SHAP values + análisis de ganancia
- 📐 **Línea Base** — regresión logística/lineal

</td>
<td width="50%">

### 📁 Formatos soportados
- 📊 **CSV** — separado por comas o punto y coma
- 📗 **Excel** — `.xlsx` y `.xls`
- 📝 **TXT** — texto delimitado
- 📄 **PDF** — extracción de tablas automática

</td>
</tr>
<tr>
<td width="50%">

### 🧠 Análisis Avanzado
- 🔍 **SHAP Values** — beeswarm, waterfall, bar chart
- 📈 **Técnica del Codo** — punto óptimo automático
- 🎯 **Predicción Individual** — gauge de riesgo en tiempo real
- 📡 **Radar de modelos** — comparación multidimensional

</td>
<td width="50%">

### 🎨 Interfaz Futurista
- 🌑 **Tema dark** con glassmorphism y neon
- 🌐 **Gráficos 3D** interactivos con Plotly
- ✨ **Animaciones** CSS y micro-interacciones
- 📱 **Responsive** con layout adaptativo

</td>
</tr>
</table>

---

## 🚀 Demo en vivo

<div align="center">

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://arboldedecision-sfvyt5dicntzdf6miuw23w.streamlit.app/)

**👆 Haz clic para abrir la app — no requiere instalación**

</div>

---

## ⚙️ Instalación local

### Prerrequisitos

![Python](https://img.shields.io/badge/Python-3.9%2B-00d4ff?style=flat-square&logo=python&logoColor=white&labelColor=0a0e1a)
![Git](https://img.shields.io/badge/Git-requerido-f05032?style=flat-square&logo=git&logoColor=white&labelColor=0a0e1a)

### Pasos

```bash
# 1. Clonar el repositorio
git clone https://github.com/AngelTroncoso/arboldedecision.git
cd arboldedecision

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Lanzar la app
streamlit run app.py
```

> La app abre automáticamente en **http://localhost:8501** 🎉

---

## 🔬 Framework PACE

<div align="center">

```
┌─────────────────────────────────────────────────────────────────────┐
│                                                                     │
│   📋 PASO 1          📊 PASO 2         🤖 PASO 3        🚀 PASO 4  │
│   ─────────          ────────          ────────         ────────   │
│     PLAN             ANÁLISIS          CONSTRUIR        EJECUTAR   │
│                                                                     │
│  Cargar datos    EDA automático    Entrenar modelos   Resultados   │
│  Definir target  Correlaciones     Ajuste hiperparams  SHAP values │
│  Calidad datos   Outliers IQR      Técnica del codo   Predicción  │
│  Tipo problema   Narrativa IA      Radar comparativo  Reporte HTML│
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

</div>

### 1️⃣ Plan — Planificación
Carga datos clínicos en cualquier formato, revisa la calidad (completitud, unicidad, consistencia), selecciona la variable objetivo y detecta automáticamente si es clasificación o regresión.

### 2️⃣ Análisis — Exploración de Datos
Distribuciones interactivas 3D, heatmap de correlaciones con hover, detección de outliers por IQR, balance de clases y narrativa automática en español explicando cada hallazgo.

### 3️⃣ Construir — Modelado
Entrena 4 modelos en paralelo con `RandomizedSearchCV`, aplica la técnica del codo para elegir hiperparámetros óptimos, compara rendimiento en un radar chart y corona al mejor modelo con 🥇.

### 4️⃣ Ejecutar — Resultados
Reporte completo del mejor modelo, análisis SHAP en 3 vistas, predicción individual con gauge de riesgo, descarga del modelo `.pkl` y reporte `.html` con gráficos embebidos.

---

## 📦 Stack tecnológico

<div align="center">

| Categoría | Tecnologías |
|-----------|-------------|
| **Frontend** | ![Streamlit](https://img.shields.io/badge/-Streamlit-ff4b4b?style=flat-square&logo=streamlit&logoColor=white) ![Plotly](https://img.shields.io/badge/-Plotly-3f4f75?style=flat-square&logo=plotly&logoColor=white) ![CSS3](https://img.shields.io/badge/-CSS3%20Glassmorphism-00d4ff?style=flat-square&logo=css3&logoColor=white) |
| **ML / IA** | ![scikit-learn](https://img.shields.io/badge/-scikit--learn-f7931e?style=flat-square&logo=scikit-learn&logoColor=white) ![XGBoost](https://img.shields.io/badge/-XGBoost-00ff88?style=flat-square&logoColor=white) ![LightGBM](https://img.shields.io/badge/-LightGBM-7c3aed?style=flat-square&logoColor=white) |
| **Datos** | ![Pandas](https://img.shields.io/badge/-Pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/-NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![pdfplumber](https://img.shields.io/badge/-pdfplumber-ff6b35?style=flat-square&logoColor=white) |
| **Interpretabilidad** | ![SHAP](https://img.shields.io/badge/-SHAP-00d4ff?style=flat-square&logoColor=white) ![Kneed](https://img.shields.io/badge/-Kneed%20Elbow-00ff88?style=flat-square&logoColor=white) |
| **Deploy** | ![Streamlit Cloud](https://img.shields.io/badge/-Streamlit%20Cloud-ff4b4b?style=flat-square&logo=streamlit&logoColor=white) ![GitHub](https://img.shields.io/badge/-GitHub%20Actions-181717?style=flat-square&logo=github&logoColor=white) |

</div>

---

## 📂 Estructura del proyecto

```
arboldedecision/
│
├── 📄 app.py                    # Entrada principal — dashboard PACE
├── 📋 requirements.txt          # Dependencias
│
├── 📁 pages/
│   ├── 1_Plan.py               # Paso 1: Carga y calidad de datos
│   ├── 2_Analisis.py           # Paso 2: EDA interactivo
│   ├── 3_Construir.py          # Paso 3: Entrenamiento y comparación
│   ├── 4_Ejecutar.py           # Paso 4: Resultados y exportación
│   └── 5_Comparar.py           # Extra: Comparar dos datasets
│
├── 📁 utils/
│   ├── file_loader.py          # Parser universal de archivos
│   ├── preprocessing.py        # Limpieza e imputación
│   ├── models.py               # Modelos ML + hiperparámetros
│   └── visualizations.py       # Gráficos Plotly y matplotlib
│
└── 📁 assets/
    └── style.css               # Tema dark futurista + glassmorphism
```

---

## ⚠️ Aviso Legal

<div align="center">

```
╔══════════════════════════════════════════════════════════════════════╗
║  ⚕️  SOLO PARA FINES EDUCATIVOS Y DE INVESTIGACIÓN                  ║
║                                                                      ║
║  Los resultados generados NO reemplazan el criterio médico           ║
║  profesional. Siempre consulte a un especialista de la salud         ║
║  para decisiones clínicas. No se garantiza la exactitud             ║
║  diagnóstica de ningún modelo generado por esta plataforma.          ║
╚══════════════════════════════════════════════════════════════════════╝
```

</div>

---

<div align="center">

**Desarrollado con ❤️ por [Angel Troncoso](https://github.com/AngelTroncoso)**

[![GitHub followers](https://img.shields.io/github/followers/AngelTroncoso?style=social)](https://github.com/AngelTroncoso)
[![GitHub stars](https://img.shields.io/github/stars/AngelTroncoso/arboldedecision?style=social)](https://github.com/AngelTroncoso/arboldedecision)

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:7c3aed,50:00d4ff,100:0a0e1a&height=120&section=footer" width="100%"/>

</div>
