# Simulador EM y Clasificador Diagnóstico (GMM & PCA)

Aplicación de escritorio desarrollada en **Python (Tkinter)** diseñada para el análisis estadístico, reducción de dimensionalidad mediante **PCA**, entrenamiento de **Modelos de Mezclas Gaussianas (GMM)** con el algoritmo **Expectation-Maximization (EM)** y clasificación diagnóstica (Benigno vs. Maligno) con evaluación de métricas clínicas.

---

## Características Principales

El sistema integra un flujo de trabajo completo dividido en cinco módulos interactivos:

### 1. Análisis de Componentes Principales (PCA)
* **Reducción de Dimensionalidad:** Estandarización automática (`StandardScaler`) y cálculo de matrices de varianza-covarianza originales y ortogonales.
* **Cálculo de Retención:** Evaluación interactiva del porcentaje de varianza retenida y perdida según el número de componentes seleccionados.
* **Buscador Inteligente de Combinaciones:** Evalúa subconjuntos de variables (\(k = 2 \dots 9\)) optimizando por **Máxima Varianza Explicada (PC1)** o **Máxima Separabilidad B/M (Índice de Fisher)**.
* **Exportación:** Guarda las combinaciones óptimas en JSON (`pca_saved_combos.json`) y exporta los componentes transformados a Excel en `ArchivosPC/`.

### 2. Simulador del Algoritmo EM (1D, 2D y N-Dimensional)
Entrenamiento de mezclas de dos distribuciones normales (\(\pi_1 \mathcal{N}_1 + \pi_2 \mathcal{N}_2\)) con soporte para:
* **EM Univariado (1D):** Histograma de densidad, superposición iterativa de curvas (N₁, N₂ y Mezcla), visualización de ecuaciones por iteración y parámetros finales.
* **EM Bivariado (2D) y Vista 3D:** Gráficas de contorno en 2D y superficies de densidad de probabilidad interactivas en 3D.
* **EM Multivariado (ND):** Soporte para 3 o más variables simultáneas con matrices de covarianza **Diagonal** o **Completa**.
* **Opciones Avanzadas de Entrenamiento:**
  * Métodos de inicialización: `50/50`, `63/37` y `K-Means`.
  * Control de tolerancia de convergencia (\(\epsilon \in \{10^{-4}, 10^{-6}, 10^{-8}\}\)) y número máximo de iteraciones.
  * **Historial de Parámetros:** Almacenamiento persistente en `em_saved_records.json` para reutilizar modelos entrenados.

### 3. Clasificador Diagnóstico (GMM)
Clasificación probabilística basada en el teorema de Bayes para determinar la probabilidad posterior de malignidad \(P(M \mid x)\):
* Modos **Univariado**, **Bivariado** y **Multivariado**.
* Carga automática de parámetros entrenados desde el historial EM.
* **Ajuste Dinámico de Umbral:** Control deslizante en tiempo real para modificar el umbral de decisión \(P(M) \in [0.10, 0.90]\).
* Exportación de resultados cartesianos, probabilidades posteriores y diagnósticos finales (`B` / `M`) a Excel en `diagnostico/`.

### 4. Verificación de Exactitud y Comparador de Informes
* **Evaluación Clínica:** Compara los diagnósticos predichos contra la etiqueta real (`diagnosis (M=malignant; B=benign)`) calculando **Exactitud Global**, **Sensibilidad**, **Especificidad**, Verdaderos/Falsos Positivos y Negativos.
* **Generación de Reportes:** Exporta informes técnicos detallados en `.txt` dentro de `Informe de exactitud de diagnosticos/`.
* **Comparador de Informes y Tabla Directa:** Permite contrastar dos reportes lado a lado, ordenarlos por exactitud o balance clínico (media armónica entre sensibilidad y especificidad) y reconstruir automáticamente la receta de entrenamiento.

### 5. Comparador de Gráficas
* Visor dual para comparar lado a lado las gráficas exportadas en `em_gallery/` filtrando entre análisis **Univariados** y **Bivariados**.

---

## Requisitos e Instalación

### Prerrequisitos
* **Python 3.10+** (probado en Python 3.12)
* **Tkinter** (incluido por defecto en las instalaciones estándar de Python en Windows)

### Instalación de dependencias
1. Clona este repositorio:
   ```bash
   git clone https://github.com/ELMOOY/Simulador-EM-y-clasificador-diagn-stico.git
   cd Simulador-EM-y-clasificador-diagn-stico
   ```

2. Instala las librerías necesarias:
   ```bash
   pip install numpy pandas matplotlib scipy pillow scikit-learn openpyxl
   ```

---

## Ejecución

Ejecuta el archivo principal desde la terminal:

```bash
python proyectoFV2.py
```

---

## Estructura de Directorios Generados

Al iniciar y utilizar la aplicación, se crean automáticamente las siguientes carpetas y archivos de persistencia:

```text
├── proyectoFV2.py                         # Código fuente principal
├── em_saved_records.json                  # Historial de parámetros EM entrenados
├── pca_saved_combos.json                  # Combinaciones óptimas de variables PCA
├── ArchivosPC/                            # Datasets transformados por PCA (.xlsx)
├── em_gallery/                            # Gráficas exportadas (.png)
│   ├── Univariadas/
│   ├── Bivariadas/
│   └── Multivariadas/
├── diagnostico/                           # Resultados de clasificación (.xlsx)
│   ├── Univariados/
│   ├── Bivariados/
│   └── Multivariados/
├── Informe de exactitud de diagnosticos/  # Reportes de métricas clínicas (.txt)
└── Mejores Combinaciones/                 # Reportes de búsqueda de combinaciones PCA (.txt)
```

---

## Licencia

Proyecto académico desarrollado para análisis estadístico y modelado probabilístico.
