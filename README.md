# 🏢 Análisis Predictivo del Mercado Inmobiliario en Moscú

Este repositorio contiene un proyecto completo de **Data Science, Análisis Exploratorio de Datos (EDA) y MLOps** enfocado en el mercado inmobiliario de la ciudad de Moscú. 

El proyecto integra múltiples fuentes de datos heterogéneas (propiedades usadas, desarrollos en pozo, alquileres, red de transporte público y variables macroeconómicas) para predecir precios de venta, diagnosticar patrones espaciales/temporales y registrar la trazabilidad de modelos con **MLflow** y **ngrok**.

---

## 📌 Tabla de Contenidos

1. [Visión General del Proyecto](#-visión-general-del-proyecto)
2. [Estructura de Datasets](#-estructura-de-datasets)
3. [Arquitectura e Infraestructura (MLOps)](#-arquitectura-e-infraestructura-mlops)
4. [Flujo de Trabajo y Metodología](#-flujo-de-trabajo-y-metodología)
5. [Hallazgos Clave del EDA](#-hallazgos-clave-del-eda)
6. [Resultados del Modelado](#-resultados-del-modelado)
7. [Cómo Ejecutar el Proyecto](#-cómo-ejecutar-el-proyecto)
8. [Autores](#-autores)

---

## 🎯 Visión General del Proyecto

El objetivo principal es construir un pipeline de Machine Learning capaz de predecir el **precio de venta por inmueble y metro cuadrado** (`price_rub`, `price_per_sqm`), evaluando tanto el mercado de propiedades usadas (*secondary market*) como el de desarrollos en pozo (*new builds*).

### Preguntas Clave de Negocio:
* ¿Cómo impactan la distancia al centro (`to_center_km`) y la proximidad al metro en el valor de la propiedad?
* ¿De qué manera influyen las tasas de interés del Banco Central (`cbr_key_rate_pct`) e hipotecarias (`avg_mortgage_rate_pct`) en la evolución de precios?
* ¿Por qué los modelos de venta obtienen mejor ajuste ($R^2$) que los modelos de alquileres?

---

## 📂 Estructura de Datasets

El proyecto consolida 5 fuentes de datos:

| Dataset | Descripción | Rol en el Proyecto |
| :--- | :--- | :--- |
| `secondary_market.csv` | Transacciones de propiedades usadas. | Base principal del target (Ventas Usadas). |
| `new_builds.csv` | Publicaciones de desarrollos nuevos / en pozo. | Base del target (Ventas Nuevas). |
| `rentals.csv` | Oferta del mercado de alquileres. | Evaluación comparativa de modelos de renta. |
| `metro_stations.csv` | Estaciones, líneas y coordenadas GPS. | Enriquecimiento de características espaciales. |
| `district_prices_monthly.csv` | Serie temporal con promedios e indicadores macro. | Variables exógenas (Tasas, tendencias). |

---

## 🛠️ Arquitectura e Infraestructura (MLOps)

```
┌────────────────────────────────────────────────────────┐
│               Jupyter Notebook / Colab                 │
│  [ Carga y Limpieza ] ──> [ Feature Engineering ]      │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
               ┌───────────────────────┐
               │    MLflow Server      │
               │  (Params, Metrics,    │
               │   Artifacts, Models)  │
               └───────────┬───────────┘
                           │
                           ▼
               ┌───────────────────────┐
               │     ngrok Tunnel      │
               │  (Interfaz Web Public)│
               └───────────────────────┘
```

* **MLflow:** Registro centralizado de parámetros de entrenamiento, métricas de evaluación ($R^2$, $RMSE$, $MAE$) y conservación de artefactos.
* **ngrok:** Creación de un túnel seguro HTTP/HTTPS para acceder a la UI de MLflow desde cualquier navegador remoto.

---

## 📋 Flujo de Trabajo y Metodología

1. **Diagnóstico y Limpieza de Datos:**
   * Detección e imputación de 129 nulos en variables de variación mensual (`secondary_mom_change_pct`, `newbuild_mom_change_pct`).
   * Conversión de cadenas a tipos de datos temporales `year-month`.
2. **Transformación de Datos:**
   * Aplicación de **transformación logarítmica** ($\ln(\text{price})$) para reducir el sesgo positivo (*right-skewed*) causado por propiedades de ultra lujo.
3. **Feature Engineering:**
   * Cálculo de métricas de proporción (`living_area / total_area`).
   * Distancia espacial a estaciones de metro más cercanas y al centro de Moscú.
   * Inclusión de retardos temporales (*lags*) de 2 a 3 meses en la tasa hipotecaria.
4. **Modelado Predictivo y Evaluación:**
   * Entrenamiento y comparación de modelos de regresión para las tres líneas de mercado (Ventas Usadas, Ventas Nuevas y Alquileres).

---

## 📊 Hallazgos Clave del EDA

* **Estructura Concéntrica de Precios:** La distancia al centro de la ciudad (`to_center_km`) y los minutos a pie hacia el metro más cercano (`metro_distance_min`) son los predictores espaciales con mayor peso sobre el precio por $m^2$.
* **Efecto de la Política Monetaria:** Existe una relación inversamente proporcional entre las tasas hipotecarias y el precio promedio de mercado, con un desfase de 2 a 3 meses en la reacción del mercado.
* **Descarte de Variables MoM:** Las variables de variación porcentual mes a mes (`MoM_change_pct`) fueron excluidas del modelo final por generar **Data Leakage**, alta colinealidad e introducir ruido por volatilidad de corto plazo.

---

## 📈 Resultados del Modelado

Al comparar las tres unidades de mercado, se obtuvieron las siguientes conclusiones:

```
R² Score por Unidad de Mercado:
─────────────────────────────────────────────────────
Ventas Usadas  [████████████████████████░░] High R²
Ventas Nuevas  [██████████████████████░░░░] High/Medium R²
Alquileres     [████████████░░░░░░░░░░░░░░] Lower R²
─────────────────────────────────────────────────────
```

* **Ventas (Usados y Nuevos):** Registran los mayores coeficientes de determinación ($R^2$). Las variables físicas (superficie, ambientes, antigüedad) y de ubicación explican con gran precisión el valor de compra-venta.
* **Alquileres:** Presentan un $R^2$ significativamente menor. Esto se debe a que la renta depende de factores cualitativos no capturados en los datasets estructurados (amoblado, estado de mantenimiento, equipamiento interno) y a una mayor volatilidad en la fijación informal de precios por parte de propietarios.

---

## 🚀 Cómo Ejecutar el Proyecto

### Requisitos Previos

```bash
pip install pandas numpy scikit-learn matplotlib seaborn mlflow pyngrok
```

### Pasos de Ejecución

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com/tu-usuario/analisis-inmobiliario-moscu.git
   cd analisis-inmobiliario-moscu
   ```

2. **Configurar el Token de ngrok:**
   Configura tu token de autenticación en las variables de entorno o dentro del notebook:
   ```python
   import os
   os.environ["NGROK_AUTHTOKEN"] = "TU_TOKEN_AQUI"
   ```

3. **Ejecutar el Notebook:**
   Abre el archivo `.ipynb` en Jupyter Notebook, Google Colab o VS Code y ejecuta las celdas secuencialmente.

4. **Acceder a MLflow UI:**
   Al ejecutar la celda de inicio de MLflow y ngrok, copia la URL pública generada (`https://xxxx.ngrok-free.app`) para visualizar el panel de tracking.

---

## 👥 Autores

Trabajo académico desarrollado por:
* **Samuel Verazay** - [*samuelverazay*](https://github.com/samuelverazay)
* **Nazarena Villafañez** - [*naza625*](https://github.com/naza625)

---
*Proyecto desarrollado con fines académicos para la evaluación y modelado predictivo del mercado inmobiliario.*
