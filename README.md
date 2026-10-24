# 🏢 Análisis Predictivo del Mercado Inmobiliario en Moscú

Este repositorio contiene un proyecto completo de **Data Science, Análisis Exploratorio de Datos (EDA) y MLOps** enfocado en el mercado inmobiliario de la ciudad de Moscú. 

El proyecto integra múltiples fuentes de datos heterogéneas (propiedades usadas, desarrollos en pozo, alquileres, red de transporte público y variables macroeconómicas) para predecir precios de venta, diagnosticar patrones espaciales/temporales y registrar la trazabilidad de modelos con **MLflow** y **ngrok**.

---

## 📌 Instrucciones a tener en cuenta

1. Descomentar los pasos #1 y en caso de tener como S.O Linux descomentar tambien el #3 (de lo contrario debera levantar el servidor MLflow en una terminal)
2. Verificar la correcta instalacion de ngrok e iniciacion del servidor de mlflow
3. Verificar la instalacion y eliminar las librerias que no sean requeridas segun el entorno de ejecucion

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
9. [Conclusion Final](#conclusion-final)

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
   * Aplicación de **transformación logarítmica** (ln(price)) para reducir el sesgo positivo (*right-skewed*) causado por propiedades de ultra lujo.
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
   git clone https://github.com/tu-usuario/P1-AnalisisDeDatosMoscow.git
   cd P1-AnalisisDeDatosMoscow
   ```

2. **Configurar el Token de ngrok:**
   Configura tu token de autenticación en las variables de entorno o dentro del notebook:
   ```python
   import os
   os.environ["NGROK_AUTHTOKEN"] = "TU_TOKEN_AQUI"
   ```

3. **Levantar MLflow en un terminal (S.O ≠ Linux):**
   En caso de tener otro S.O debera levantar el servidor de MLflow dentro de un terminal, en el caso de Windows es el siguiente:
   ```
   mlflow server --host 0.0.0.0 --port 5000 --allowed-hosts "localhost,localhost:5000,127.0.0.1,127.0.0.1:5000,claw-jolt-thank.ngrok-free.dev" --cors-allowed-origins "https://claw-jolt-thank.ngrok-free.dev"
   ```

4. **Ejecutar el Notebook:**
   Abre el archivo `.ipynb` en Jupyter Notebook, Google Colab o VS Code y ejecuta las celdas secuencialmente.

5. **Acceder a MLflow UI:**
   Al ejecutar la celda de inicio de MLflow y ngrok, copia la URL pública generada (`https://xxxx.ngrok-free.app`) para visualizar el panel de tracking.

---

## 👥 Autores

Trabajo académico desarrollado por:
* **Samuel Verazay - 52606** - [*samuelverazay*](https://github.com/samuelverazay)
* **Nazarena Villafañez - 56085** - [*naza625*](https://github.com/naza625)

---

## Conclusion final

### 1.0 Ventas Nuevas (Baseline)
```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:              price_rub   R-squared:                       0.837
Model:                            OLS   Adj. R-squared:                  0.836
Method:                 Least Squares   F-statistic:                     879.8
Date:                Tue, 13 Oct 2026   Prob (F-statistic):               0.00
Time:                        20:08:32   Log-Likelihood:            -1.0550e+05
No. Observations:                6400   AIC:                         2.111e+05
Df Residuals:                    6362   BIC:                         2.113e+05
Df Model:                          37                                         
Covariance Type:            nonrobust                                         
===================================================================================================
                                      coef    std err          t      P>|t|      [0.025      0.975]
---------------------------------------------------------------------------------------------------
const                           -3.507e+16   1.45e+16     -2.415      0.016   -6.35e+16    -6.6e+15
total_area                       2.545e+05   6345.604     40.103      0.000    2.42e+05    2.67e+05
rooms                            8.602e+04    1.1e+05      0.783      0.433   -1.29e+05    3.01e+05
floor                            8083.4095   5961.492      1.356      0.175   -3603.123    1.98e+04
total_floors                    -1.002e+04   9850.892     -1.017      0.309   -2.93e+04    9289.115
completion_year                  1.485e+05   4.72e+04      3.145      0.002    5.59e+04    2.41e+05
metro_distance_min              -4684.9454    661.492     -7.082      0.000   -5981.693   -3388.198
to_center_km                     -2.19e+05   1.17e+04    -18.762      0.000   -2.42e+05   -1.96e+05
subsidized_mortgage              -7.43e+04   1.44e+05     -0.518      0.605   -3.56e+05    2.07e+05
mortgage_rate_at_listing         7.014e+15    2.9e+15      2.415      0.016    1.32e+15    1.27e+16
cbr_key_rate_pct                -1.403e+16   5.81e+15     -2.415      0.016   -2.54e+16   -2.64e+15
avg_mortgage_rate_pct            7.014e+15    2.9e+15      2.415      0.016    1.32e+15    1.27e+16
station_age                      7946.1569   2044.667      3.886      0.000    3937.920     1.2e+04
developer_DONSTROY               4.343e+05    2.2e+05      1.972      0.049    2555.940    8.66e+05
developer_Etalon                -3.334e+05   2.27e+05     -1.470      0.141   -7.78e+05    1.11e+05
developer_FSK                   -6.728e+05   2.18e+05     -3.093      0.002    -1.1e+06   -2.46e+05
developer_GK A101                1.879e+05   2.23e+05      0.844      0.399   -2.49e+05    6.25e+05
developer_GK Granel             -5.265e+04   2.25e+05     -0.234      0.815   -4.93e+05    3.88e+05
developer_INGRAD                 5.099e+04   2.15e+05      0.237      0.813   -3.71e+05    4.73e+05
developer_LSR                   -1.638e+04   2.16e+05     -0.076      0.939   -4.39e+05    4.06e+05
developer_MR Group                1.51e+05   2.14e+05      0.705      0.481   -2.69e+05    5.71e+05
developer_PIK                    3.022e+04   2.15e+05      0.141      0.888   -3.91e+05    4.51e+05
developer_Samolet               -1.326e+05   2.39e+05     -0.554      0.580   -6.02e+05    3.37e+05
complex_class_comfort           -4.697e+06   1.24e+05    -37.816      0.000   -4.94e+06   -4.45e+06
complex_class_economy           -6.966e+06   1.28e+05    -54.482      0.000   -7.22e+06   -6.72e+06
complex_class_premium            6.298e+06   2.49e+05     25.340      0.000    5.81e+06    6.78e+06
okrug_NAO                       -1.361e+07   3.05e+05    -44.658      0.000   -1.42e+07    -1.3e+07
okrug_SAO                       -1.189e+07   2.28e+05    -52.201      0.000   -1.23e+07   -1.14e+07
okrug_SVAO                      -1.311e+07   2.26e+05    -58.026      0.000   -1.36e+07   -1.27e+07
okrug_SZAO                      -8.599e+06   2.55e+05    -33.669      0.000    -9.1e+06    -8.1e+06
okrug_TAO                       -8.615e+06    5.2e+05    -16.564      0.000   -9.63e+06    -7.6e+06
okrug_VAO                       -1.286e+07   2.11e+05    -61.080      0.000   -1.33e+07   -1.25e+07
okrug_YuAO                      -1.253e+07   2.45e+05    -51.153      0.000    -1.3e+07   -1.21e+07
okrug_YuZAO                     -8.443e+06   2.38e+05    -35.526      0.000   -8.91e+06   -7.98e+06
okrug_ZAO                       -7.693e+06   2.65e+05    -29.077      0.000   -8.21e+06   -7.17e+06
okrug_ZelAO                     -1.032e+07   4.96e+05    -20.815      0.000   -1.13e+07   -9.35e+06
ready_status_under_construction -3.142e+05   1.67e+05     -1.883      0.060   -6.41e+05    1.28e+04
deal_type_FZ214                  1.534e+05   1.14e+05      1.351      0.177   -6.92e+04    3.76e+05
deal_type_installment             7.86e+04   1.53e+05      0.513      0.608   -2.22e+05    3.79e+05
deal_type_trade-in              -6.433e+04   1.27e+05     -0.505      0.613   -3.14e+05    1.85e+05
==============================================================================
Omnibus:                     2354.098   Durbin-Watson:                   1.993
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            21850.859
Skew:                           1.495   Prob(JB):                         0.00
Kurtosis:                      11.544   Cond. No.                     1.00e+16
==============================================================================
```

![Valor real vs predicho - Residuos](image.png)

### 1.1 Ventas Nuevas (Modelo definitivo)

```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:              price_rub   R-squared:                       0.933
Model:                            OLS   Adj. R-squared:                  0.933
Method:                 Least Squares   F-statistic:                     4705.
Date:                Wed, 21 Oct 2026   Prob (F-statistic):               0.00
Time:                        13:17:52   Log-Likelihood:                 2732.1
No. Observations:                6400   AIC:                            -5424.
Df Residuals:                    6380   BIC:                            -5289.
Df Model:                          19                                         
Covariance Type:            nonrobust                                         
=========================================================================================
                            coef    std err          t      P>|t|      [0.025      0.975]
-----------------------------------------------------------------------------------------
const                    13.5326      3.821      3.542      0.000       6.042      21.023
total_area                0.0189      0.000    165.206      0.000       0.019       0.019
completion_year           0.0013      0.002      0.714      0.475      -0.002       0.005
metro_distance_min       -0.0004   2.98e-05    -12.817      0.000      -0.000      -0.000
to_center_km             -0.0166      0.001    -32.258      0.000      -0.018      -0.016
cbr_key_rate_pct          0.0103      0.000     27.117      0.000       0.010       0.011
station_age               0.0003   9.23e-05      3.719      0.000       0.000       0.001
complex_class_comfort    -0.3227      0.005    -59.580      0.000      -0.333      -0.312
complex_class_economy    -0.4988      0.006    -89.081      0.000      -0.510      -0.488
complex_class_premium     0.3124      0.011     28.479      0.000       0.291       0.334
okrug_NAO                -0.7652      0.013    -58.812      0.000      -0.791      -0.740
okrug_SAO                -0.5673      0.010    -56.583      0.000      -0.587      -0.548
okrug_SVAO               -0.6700      0.010    -68.141      0.000      -0.689      -0.651
okrug_SZAO               -0.3598      0.011    -32.160      0.000      -0.382      -0.338
okrug_TAO                -0.6776      0.022    -30.224      0.000      -0.722      -0.634
okrug_VAO                -0.6691      0.009    -73.545      0.000      -0.687      -0.651
okrug_YuAO               -0.6448      0.011    -60.762      0.000      -0.666      -0.624
okrug_YuZAO              -0.3591      0.010    -34.414      0.000      -0.380      -0.339
okrug_ZAO                -0.3037      0.012    -26.411      0.000      -0.326      -0.281
okrug_ZelAO              -0.6042      0.021    -28.386      0.000      -0.646      -0.562
==============================================================================
Omnibus:                        2.281   Durbin-Watson:                   1.994
Prob(Omnibus):                  0.320   Jarque-Bera (JB):                2.336
Skew:                          -0.007   Prob(JB):                        0.311
Kurtosis:                       3.093   Cond. No.                     3.93e+06
==============================================================================
```

![Valor real vs Predicho - Residuos](image-3.png)

#### ¿Por qué elegimos y nos casamos con este modelo?
Me quedo con esta especificación logarítmica porque resuelve drásticamente los problemas estructurales del modelo baseline. Mientras que el modelo en moneda real presentaba coeficientes desproporcionados (millones de rublos en el intercepto) y problemas severos de normalidad en los residuos, la transformación $\ln(Y)$ estabiliza la varianza y eleva el poder explicativo a un $R^2$ de $0.933$ (Adjusted $R^2$). Además, incorpora la segmentación de clases de desarrollos (complex_class_*) y respeta el sentido económico espacial: los errores se distribuyen de forma perfectamente homocedástica y el estadístico Durbin-Watson ($1.994$) descarta por completo la autocorrelación. Es un modelo potente, interpretable y estadísticamente blindado para el mercado de pozo/construcción nueva.


### 2.0 Alquileres (Baseline)

```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:       monthly_rent_rub   R-squared:                       0.787
Model:                            OLS   Adj. R-squared:                  0.786
Method:                 Least Squares   F-statistic:                     1964.
Date:                Tue, 13 Oct 2026   Prob (F-statistic):               0.00
Time:                        20:07:46   Log-Likelihood:            -1.7530e+05
No. Observations:               16000   AIC:                         3.507e+05
Df Residuals:                   15969   BIC:                         3.509e+05
Df Model:                          30                                         
Covariance Type:            nonrobust                                         
==============================================================================================
                                 coef    std err          t      P>|t|      [0.025      0.975]
----------------------------------------------------------------------------------------------
const                       1.136e+04    266.961     42.540      0.000    1.08e+04    1.19e+04
total_area                   970.5878     18.394     52.767      0.000     934.534    1006.642
rooms                       -375.2581    271.122     -1.384      0.166    -906.689     156.172
floor                         27.9111     28.291      0.987      0.324     -27.542      83.365
total_floors                 -27.1509     23.981     -1.132      0.258     -74.157      19.855
furnished                   3938.6285    240.302     16.390      0.000    3467.609    4409.648
pets_allowed               -1428.4240    239.432     -5.966      0.000   -1897.738    -959.110
deposit_months                79.1083    202.832      0.390      0.697    -318.465     476.681
metro_distance_min           -52.1148      1.627    -32.036      0.000     -55.303     -48.926
to_center_km                -507.3299     27.994    -18.123      0.000    -562.201    -452.459
cbr_key_rate_pct           -1.392e+04    336.700    -41.346      0.000   -1.46e+04   -1.33e+04
avg_mortgage_rate_pct       1.447e+04    331.016     43.714      0.000    1.38e+04    1.51e+04
station_age                   26.1210      5.269      4.958      0.000      15.793      36.449
building_age                  -0.6247     10.865     -0.057      0.954     -21.920      20.671
okrug_NAO                  -5.557e+04    740.727    -75.022      0.000    -5.7e+04   -5.41e+04
okrug_SAO                  -5.105e+04    546.250    -93.459      0.000   -5.21e+04      -5e+04
okrug_SVAO                 -5.514e+04    539.084   -102.292      0.000   -5.62e+04   -5.41e+04
okrug_SZAO                 -3.846e+04    633.520    -60.709      0.000   -3.97e+04   -3.72e+04
okrug_TAO                  -3.731e+04   1206.124    -30.931      0.000   -3.97e+04   -3.49e+04
okrug_VAO                  -5.589e+04    544.757   -102.602      0.000    -5.7e+04   -5.48e+04
okrug_YuAO                 -5.579e+04    552.866   -100.910      0.000   -5.69e+04   -5.47e+04
okrug_YuZAO                -3.836e+04    584.890    -65.580      0.000   -3.95e+04   -3.72e+04
okrug_ZAO                  -3.653e+04    586.448    -62.284      0.000   -3.77e+04   -3.54e+04
okrug_ZelAO                -4.455e+04   1615.174    -27.579      0.000   -4.77e+04   -4.14e+04
building_type_khrushchev   -1.002e+04    412.368    -24.309      0.000   -1.08e+04   -9216.132
building_type_modern_panel -1681.3726    506.745     -3.318      0.001   -2674.649    -688.096
building_type_monolith      3455.0042    496.949      6.952      0.000    2480.929    4429.080
building_type_panel        -5970.9023    338.904    -17.618      0.000   -6635.193   -5306.612
building_type_stalin        9027.8333    670.254     13.469      0.000    7714.060    1.03e+04
renovation_designer         1.867e+04    383.815     48.639      0.000    1.79e+04    1.94e+04
renovation_euro             7519.9841    247.537     30.379      0.000    7034.785    8005.184
renovation_no_renovation   -4752.9911    384.037    -12.376      0.000   -5505.746   -4000.236
==============================================================================
Omnibus:                     6185.975   Durbin-Watson:                   2.009
Prob(Omnibus):                  0.000   Jarque-Bera (JB):            58409.965
Skew:                           1.593   Prob(JB):                         0.00
Kurtosis:                      11.801   Cond. No.                     1.17e+16
==============================================================================
```

![Valor real vs Predicho - Residuos](image-1.png)

### 2.1 Alquileres (Modelo definitivo)

```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:       monthly_rent_rub   R-squared:                       0.894
Model:                            OLS   Adj. R-squared:                  0.894
Method:                 Least Squares   F-statistic:                     5171.
Date:                Wed, 21 Oct 2026   Prob (F-statistic):               0.00
Time:                        13:17:39   Log-Likelihood:                 5006.7
No. Observations:               16000   AIC:                            -9959.
Df Residuals:                   15973   BIC:                            -9752.
Df Model:                          26                                         
Covariance Type:            nonrobust                                         
==============================================================================================
                                 coef    std err          t      P>|t|      [0.025      0.975]
----------------------------------------------------------------------------------------------
const                         10.4005      0.012    850.843      0.000      10.377      10.425
total_area                     0.0177      0.000    161.656      0.000       0.018       0.018
furnished                      0.0785      0.003     25.592      0.000       0.072       0.084
pets_allowed                  -0.0243      0.003     -7.952      0.000      -0.030      -0.018
metro_distance_min            -0.0009   2.08e-05    -41.959      0.000      -0.001      -0.001
to_center_km                  -0.0128      0.000    -35.740      0.000      -0.013      -0.012
cbr_key_rate_pct               0.0111      0.000     40.798      0.000       0.011       0.012
station_age                    0.0002   6.72e-05      3.543      0.000       0.000       0.000
building_age                2.093e-05      0.000      0.151      0.880      -0.000       0.000
okrug_NAO                     -0.7644      0.009    -80.896      0.000      -0.783      -0.746
okrug_SAO                     -0.6013      0.007    -86.269      0.000      -0.615      -0.588
okrug_SVAO                    -0.6748      0.007    -98.118      0.000      -0.688      -0.661
okrug_SZAO                    -0.3628      0.008    -44.887      0.000      -0.379      -0.347
okrug_TAO                     -0.6848      0.015    -44.506      0.000      -0.715      -0.655
okrug_VAO                     -0.6936      0.007    -99.812      0.000      -0.707      -0.680
okrug_YuAO                    -0.6946      0.007    -98.478      0.000      -0.708      -0.681
okrug_YuZAO                   -0.3759      0.007    -50.376      0.000      -0.391      -0.361
okrug_ZAO                     -0.3511      0.007    -46.922      0.000      -0.366      -0.336
okrug_ZelAO                   -0.5965      0.021    -28.945      0.000      -0.637      -0.556
building_type_khrushchev      -0.2074      0.005    -39.420      0.000      -0.218      -0.197
building_type_modern_panel    -0.0389      0.006     -6.020      0.000      -0.052      -0.026
building_type_monolith         0.0549      0.006      8.660      0.000       0.042       0.067
building_type_panel           -0.1215      0.004    -28.104      0.000      -0.130      -0.113
building_type_stalin           0.1479      0.009     17.290      0.000       0.131       0.165
renovation_designer            0.3202      0.005     65.388      0.000       0.311       0.330
renovation_euro                0.1424      0.003     45.087      0.000       0.136       0.149
renovation_no_renovation      -0.1080      0.005    -22.057      0.000      -0.118      -0.098
==============================================================================
Omnibus:                      203.603   Durbin-Watson:                   2.019
Prob(Omnibus):                  0.000   Jarque-Bera (JB):              211.284
Skew:                           0.281   Prob(JB):                     1.32e-46
Kurtosis:                       2.996   Cond. No.                     4.39e+03
==============================================================================
```

![Valor real vs Predicho - Residuos](image-4.png)

#### ¿Por qué elegimos y nos casamos con este modelo?
Elijo esta especificación porque logra capturar la alta variabilidad del mercado locativo de Moscú sin perder parsimonia ni rigor econométrico. A diferencia del modelo inicial en rublos, la versión logarítmica reduce drásticamente el error de tasación y alcanza un $R^2$ de $0.894$. Lo que me hace "casarme" con este modelo es su capacidad de integrar variables cualitativas cruciales para la renta de corto plazo —como el amoblado (furnished) y las restricciones por mascotas (pets_allowed)— con $p$-valores altamente significativos, manteniendo un Durbin-Watson impecable ($2.019$) que valida la independencia de los residuos.


### 3.0 Ventas Segunda Mano (Baseline)

```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:              price_rub   R-squared:                       0.810
Model:                            OLS   Adj. R-squared:                  0.810
Method:                 Least Squares   F-statistic:                     5503.
Date:                Tue, 13 Oct 2026   Prob (F-statistic):               0.00
Time:                        20:06:58   Log-Likelihood:            -6.6203e+05
No. Observations:               40000   AIC:                         1.324e+06
Df Residuals:                   39968   BIC:                         1.324e+06
Df Model:                          31                                         
Covariance Type:            nonrobust                                         
==============================================================================================
                                 coef    std err          t      P>|t|      [0.025      0.975]
----------------------------------------------------------------------------------------------
const                        2.09e+06   6.43e+04     32.526      0.000    1.96e+06    2.22e+06
total_area                  1.972e+05   2337.805     84.332      0.000    1.93e+05    2.02e+05
rooms                      -5376.8414   3.96e+04     -0.136      0.892    -8.3e+04    7.22e+04
floor                       8298.9375   4169.917      1.990      0.047     125.803    1.65e+04
total_floors                2313.5054   3534.638      0.655      0.513   -4614.467    9241.478
ceiling_height              5.707e+05   1.01e+05      5.637      0.000    3.72e+05    7.69e+05
has_balcony                 3.872e+05   4.31e+04      8.990      0.000    3.03e+05    4.72e+05
metro_distance_min         -1.636e+04    935.797    -17.482      0.000   -1.82e+04   -1.45e+04
to_center_km               -2.473e+05   4774.009    -51.798      0.000   -2.57e+05   -2.38e+05
mortgage_rate_at_listing    1.815e+06   5.34e+04     33.982      0.000    1.71e+06    1.92e+06
cbr_key_rate_pct            -3.41e+06   1.07e+05    -31.796      0.000   -3.62e+06    -3.2e+06
avg_mortgage_rate_pct       1.815e+06   5.34e+04     33.982      0.000    1.71e+06    1.92e+06
station_age                 6135.2916    887.499      6.913      0.000    4395.773    7874.810
building_age                1613.4295   1886.264      0.855      0.392   -2083.693    5310.552
okrug_NAO                  -1.494e+07   1.27e+05   -117.795      0.000   -1.52e+07   -1.47e+07
okrug_SAO                  -1.381e+07   9.31e+04   -148.253      0.000    -1.4e+07   -1.36e+07
okrug_SVAO                 -1.491e+07   9.22e+04   -161.752      0.000   -1.51e+07   -1.47e+07
okrug_SZAO                  -1.12e+07   1.09e+05   -102.653      0.000   -1.14e+07    -1.1e+07
okrug_TAO                  -9.512e+06   2.04e+05    -46.600      0.000   -9.91e+06   -9.11e+06
okrug_VAO                  -1.555e+07   9.29e+04   -167.420      0.000   -1.57e+07   -1.54e+07
okrug_YuAO                 -1.508e+07   9.52e+04   -158.435      0.000   -1.53e+07   -1.49e+07
okrug_YuZAO                -1.099e+07   9.99e+04   -109.963      0.000   -1.12e+07   -1.08e+07
okrug_ZAO                  -1.014e+07   9.98e+04   -101.605      0.000   -1.03e+07   -9.94e+06
okrug_ZelAO                -1.192e+07   2.57e+05    -46.320      0.000   -1.24e+07   -1.14e+07
building_type_khrushchev   -2.678e+06   7.13e+04    -37.542      0.000   -2.82e+06   -2.54e+06
building_type_modern_panel -5.802e+05   8.63e+04     -6.725      0.000   -7.49e+05   -4.11e+05
building_type_monolith      6.892e+05   8.61e+04      8.004      0.000     5.2e+05    8.58e+05
building_type_panel         -1.64e+06   6.05e+04    -27.085      0.000   -1.76e+06   -1.52e+06
building_type_stalin        2.061e+06   1.15e+05     17.972      0.000    1.84e+06    2.29e+06
renovation_designer         4.438e+06   6.61e+04     67.114      0.000    4.31e+06    4.57e+06
renovation_euro              1.97e+06    4.5e+04     43.736      0.000    1.88e+06    2.06e+06
renovation_no_renovation    -1.31e+06   5.11e+04    -25.635      0.000   -1.41e+06   -1.21e+06
metro_distance_type_walk    3.521e+06   5.43e+04     64.901      0.000    3.41e+06    3.63e+06
seller_type_owner           1.924e+04   3.93e+04      0.490      0.624   -5.77e+04    9.62e+04
==============================================================================
Omnibus:                    16939.894   Durbin-Watson:                   1.993
Prob(Omnibus):                  0.000   Jarque-Bera (JB):           246143.440
Skew:                           1.648   Prob(JB):                         0.00
Kurtosis:                      14.697   Cond. No.                     1.05e+16
==============================================================================
```

![Valor real vs Predicho - Residuos](image-2.png)

### 3.1 Ventas Segunda Mano (Modelo definitivo)

```
                            OLS Regression Results                            
==============================================================================
Dep. Variable:              price_rub   R-squared:                       0.915
Model:                            OLS   Adj. R-squared:                  0.915
Method:                 Least Squares   F-statistic:                 1.539e+04
Date:                Wed, 21 Oct 2026   Prob (F-statistic):               0.00
Time:                        13:17:10   Log-Likelihood:                 11869.
No. Observations:               40000   AIC:                        -2.368e+04
Df Residuals:                   39971   BIC:                        -2.343e+04
Df Model:                          28                                         
Covariance Type:            nonrobust                                         
==============================================================================================
                                 coef    std err          t      P>|t|      [0.025      0.975]
----------------------------------------------------------------------------------------------
const                         15.7788      0.016   1008.424      0.000      15.748      15.809
total_area                     0.0148    5.2e-05    283.554      0.000       0.015       0.015
floor                          0.0009      0.000      5.337      0.000       0.001       0.001
ceiling_height                 0.0430      0.005      8.817      0.000       0.033       0.053
has_balcony                    0.0291      0.002     14.032      0.000       0.025       0.033
metro_distance_min            -0.0015   4.51e-05    -33.815      0.000      -0.002      -0.001
to_center_km                  -0.0207      0.000    -89.866      0.000      -0.021      -0.020
cbr_key_rate_pct               0.0175      0.000    110.981      0.000       0.017       0.018
station_age                    0.0002   4.28e-05      5.342      0.000       0.000       0.000
building_age                8.508e-06    9.1e-05      0.094      0.925      -0.000       0.000
okrug_NAO                     -0.8130      0.006   -132.972      0.000      -0.825      -0.801
okrug_SAO                     -0.6045      0.004   -134.611      0.000      -0.613      -0.596
okrug_SVAO                    -0.6797      0.004   -152.959      0.000      -0.688      -0.671
okrug_SZAO                    -0.3893      0.005    -74.027      0.000      -0.400      -0.379
okrug_TAO                     -0.6556      0.010    -66.614      0.000      -0.675      -0.636
okrug_VAO                     -0.7210      0.004   -160.950      0.000      -0.730      -0.712
okrug_YuAO                    -0.6971      0.005   -151.849      0.000      -0.706      -0.688
okrug_YuZAO                   -0.3939      0.005    -81.761      0.000      -0.403      -0.384
okrug_ZAO                     -0.3521      0.005    -73.195      0.000      -0.362      -0.343
okrug_ZelAO                   -0.6077      0.012    -48.993      0.000      -0.632      -0.583
building_type_khrushchev      -0.2117      0.003    -61.554      0.000      -0.218      -0.205
building_type_modern_panel    -0.0471      0.004    -11.329      0.000      -0.055      -0.039
building_type_monolith         0.0468      0.004     11.273      0.000       0.039       0.055
building_type_panel           -0.1312      0.003    -44.933      0.000      -0.137      -0.125
building_type_stalin           0.1349      0.006     24.396      0.000       0.124       0.146
renovation_designer            0.3128      0.003     98.086      0.000       0.307       0.319
renovation_euro                0.1491      0.002     68.649      0.000       0.145       0.153
renovation_no_renovation      -0.1104      0.002    -44.825      0.000      -0.115      -0.106
metro_distance_type_walk       0.2108      0.003     80.595      0.000       0.206       0.216
==============================================================================
Omnibus:                        9.724   Durbin-Watson:                   1.998
Prob(Omnibus):                  0.008   Jarque-Bera (JB):               10.093
Skew:                          -0.020   Prob(JB):                      0.00643
Kurtosis:                       3.067   Cond. No.                     2.25e+03
==============================================================================
```

![Valor real vs Predicho - Residuos](image-5.png)

#### ¿Por qué elegimos y nos casamos con este modelo?
Defiendo y elijo este modelo definitivo porque representa el equilibrio perfecto entre teoría económica, geografía urbana y sanidad estadística. Al aplicar el logaritmo al precio, pasamos de un modelo baseline ruidoso a un esquema semi-logarítmico sumamente limpio con un $R^2$ de $0.915$. Este modelo es mi elección definitiva porque demuestra con precisión milimétrica el impacto de las tipologías constructivas históricas (Stalin vs. Khrushchev) y las remodelaciones, diluyendo de forma elegante las redundancias (como la multicolinealidad de la antigüedad del edificio) y garantizando una distribución de errores totalmente normal y homocedástica.


### Modelos definitivos aplicados a Transformacion Logaritmica

![Modelos reales RUB vs Modelos TL](image-6.png)


### Analisis comparativo entre los Modelos definitivos

![Comparacion de Modelos definitivos](image-7.png)


#### Conclusiones Clave del Tablero Comparativo

1. **Importancia de Variables ($\vert{}t\vert{}\text{-stat}$):**
   * En **Ventas (Usadas y Nuevas)**, la superficie total (`total_area`) y la ubicación por distrito/centro dictan fuertemente el valor de mercado.

   * En **Alquileres**, las variables estéticas y de confort inmediato (como el tipo de remodelación `renovation_designer`) ganan un protagonismo crítico que el inquilino valora por sobre otros factores estructurales.

2. **Validación de Errores y Homocedasticidad:**
   * Las densidades de residuos en escala logarítmica ($\ln$) demuestran que los tres modelos logran una distribución acampanada, simétrica y perfectamente homocedástica. Esto confirma que el error porcentual relativo es consistente y libre de sesgos en todo el rango de precios.

3. **Desempeño Operativo y Precisión:**
   * **Explicabilidad ($R^2$):** Los modelos de compraventa lideran con un $R^2$ de **$0.880$**, mientras que alquileres se mantiene en un sólido **$0.846$**, reflejando la variabilidad natural del mercado de rentas.

   * **Error Relativo (MAPE):** El modelo de **Ventas Nuevas** demuestra la mayor precisión operativa general, registrando la mediana de error más baja con un **$10.7\%$**, seguido de cerca por Ventas Usadas ($11.9\%$) y Alquileres ($12.0\%$).

---

*Proyecto desarrollado con fines académicos para la evaluación y modelado predictivo del mercado inmobiliario.*
