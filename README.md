# FSL-Chinchero: Evaluación comparativa de algoritmos de aprendizaje de pocas muestras (Few-Shot Learning) para el reconocimiento de iconografías textiles minoritarias de Chinchero, Cusco

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900?logo=nvidia&logoColor=white)
![Licencia código](https://img.shields.io/badge/C%C3%B3digo-MIT-green)
![Licencia datos](https://img.shields.io/badge/Datos-CC%20BY--NC%204.0-lightgrey)
![Estado](https://img.shields.io/badge/Estado-Proyecto%20de%20tesis-orange)

Comparación controlada y reproducible de **Prototypical Networks**, **Matching Networks** y **Relation Networks**, con un extractor **ResNet50** común preentrenado en ImageNet, para reconocer las **siete iconografías textiles minoritarias** del conjunto de datos **CHINTEXDB-PERU28** en tareas **5-way 1-shot, 3-shot y 5-shot**.

> **Autor:** Pablo Cesar La Madrid Rojas
> Tesis para optar el Grado Académico de Magíster en Ingeniería de Sistemas e Informática con mención en Inteligencia Artificial.

> **Afiliación:** Unidad de Posgrado, Facultad de Ingeniería de Sistemas e Informática, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Perú, 2026.

> ⚠️ **Aviso:** este repositorio acompaña el **proyecto de tesis** (planteamiento, marco teórico y metodología). Los resultados experimentales todavía no se han generado; las secciones de resultados describen lo que se medirá y cómo se decidirá cada hipótesis.

---

## Tabla de contenidos

- [Resumen](#resumen)
- [Diseño experimental](#diseño-experimental)
- [Conjunto de datos](#conjunto-de-datos)
- [Protocolo episódico y pruebas estadísticas](#protocolo-episódico-y-pruebas-estadísticas)
- [Resultados esperados](#resultados-esperados)
- [Configuración experimental](#configuración-experimental)
- [Instalación](#instalación)
- [Uso](#uso)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Ética y gobernanza de datos](#ética-y-gobernanza-de-datos)
- [Licencia](#licencia)
- [Cita](#cita)

---

## Resumen

En Chinchero (Cusco) se registraron 32 iconografías textiles, de las cuales cuatro ya no se encontraron al construir CHINTEXDB-PERU28. El corpus reúne **1358 fotografías** con **101 563 instancias** anotadas en **28 clases**, con un desbalance severo (**coeficiente de Gini 0,55**): la clase más frecuente (Cuty) tiene **124,6 veces** más instancias que la menos frecuente, y **siete iconografías suman solo el 1,68 %** del total. Un clasificador convencional difícilmente reconocerá esas clases; el aprendizaje de pocas muestras busca justamente reconocer clases nuevas con uno a cinco ejemplos.

| Algoritmo | Mecanismo de comparación | Medida de similitud | Pérdida |
|---|---|---|---|
| Prototypical Networks (Snell et al., 2017) | Compara la consulta con el **prototipo** (promedio) de cada clase | Distancia euclidiana al cuadrado | Entropía cruzada |
| Matching Networks (Vinyals et al., 2016) | Compara la consulta con **cada ejemplo** del soporte, con atención | Similitud coseno | Entropía cruzada |
| Relation Networks (Sung et al., 2018) | Una **red de relación** aprende a medir el parecido | Aprendida (2 bloques conv + 2 capas densas) | Error cuadrático medio |

- **Clases de meta-prueba (7 minoritarias):** Tanke Loraypu, Llama, Chini Puytu, Juchuy MakiMaki, Weqontoy, Qente, Chunku Chili.
- **Clases de meta-entrenamiento (21 base):** las 21 iconografías restantes de CHINTEXDB-PERU28.

### Contribuciones

1. Un **protocolo episódico reproducible** sobre CHINTEXDB-PERU28, con clases disjuntas, control de fuga de información por fotografía de origen y semillas registradas.
2. La **primera línea base de Few-Shot Learning** para la iconografía textil peruana.
3. Una **comparación controlada** de tres algoritmos métricos bajo la misma red base, el mismo preprocesamiento y los mismos 600 episodios de prueba.
4. Un **análisis estadístico no paramétrico** (Friedman, Nemenyi, Page, corrección de Holm y tamaños de efecto) del desempeño global y por iconografía.

---

## Diseño experimental

Experimento computacional con un arreglo **factorial 3 × 3 de medidas repetidas**: algoritmo (3 niveles) × número de ejemplos por clase K (1, 3 y 5). Cada episodio de prueba actúa como bloque compartido por los tres algoritmos.

```
                       CHINTEXDB-PERU28 (1358 fotos, 101 563 instancias, 28 clases)
                                              │
                          ┌───────────────────┴───────────────────┐
                          ▼                                       ▼
              Extracción de recortes                    Controles de calidad
     (caja + margen 10 %, cuadrado, 224×224,      (lado menor ≥ 32 px, duplicados por
         normalización ImageNet)                   huella perceptual, foto de origen)
                          └───────────────────┬───────────────────┘
                                              ▼
                              Partición por clases (no por imágenes)
                 ┌────────────────────────────┴────────────────────────────┐
                 ▼                                                         ▼
     21 clases base (99 859 inst.)                          7 minoritarias (1704 inst.)
     Meta-entrenamiento episódico                           Meta-prueba: 600 episodios
     (selección: 16 train + 5 val)                          5-way, 15 consultas/clase,
                 │                                          anidados K=1 ⊂ K=3 ⊂ K=5
                 ▼                                                         │
   ┌──────────────────────────────────────┐                               │
   │   ResNet50 (ImageNet), último bloque │                               │
   │   residual ajustable                 │                               │
   │  ┌──────────┬───────────┬──────────┐ │                               │
   │  │ A1 Proto │ A2 Match  │ A3 Rel.  │ │ × K ∈ {1,3,5} × 3 semillas    │
   │  └──────────┴───────────┴──────────┘ │      = 27 entrenamientos      │
   └──────────────────┬───────────────────┘                               │
                      └──────────────────────────┬────────────────────────┘
                                                 ▼
                     Ficha de registro CSV: 3 × 3 × 600 × 3 = 16 200 registros
                     (exactitud, F1-macro, exhaustividad por iconografía)
                                                 ▼
                 Friedman + Nemenyi · Page · Holm · W de Kendall · IC 95 %
```

---

## Conjunto de datos

Se usa **CHINTEXDB-PERU28** (Farfan Enriquez et al., 2026), fotografías tomadas en marzo y abril de 2024 en centros textiles y ferias de Chinchero, con dos teléfonos inteligentes y una cámara digital, en condiciones reales de iluminación y fondo.

| Paso | Descripción |
|---|---|
| 1. Descarga | Versión sin partición desde Mendeley Data; verificación de imágenes, clases e instancias |
| 2. Recortes | A partir de las cajas delimitadoras, margen de 10 %, completado a cuadrado sin deformar, 224 × 224 px |
| 3. Calidad | Exclusión de recortes < 32 px, detección de duplicados, registro de la fotografía de origen |
| 4. Partición | Por clases: 21 base para meta-entrenamiento y 7 minoritarias para meta-prueba |
| 5. Episodios | Generación y guardado de las listas de episodios de validación y prueba con semillas fijas |

### Iconografías minoritarias (meta-prueba)

| Iconografía | ID | Instancias | % del corpus | Veces menos que Cuty | Relación con las clases base |
|---|---|---:|---:|---:|---|
| Tanke Loraypu | 027 | 396 | 0,39 | 31,1 | Variante de Loraypu |
| Llama | 009 | 359 | 0,35 | 34,3 | Motivo figurativo (camélido) |
| Chini Puytu | 004 | 300 | 0,30 | 41,1 | Variante de Tanke Churu |
| Juchuy MakiMaki | 021 | 298 | 0,29 | 41,4 | Variante de Maki |
| Weqontoy | 017 | 149 | 0,15 | 82,8 | Motivo figurativo (planta) |
| Qente | 014 | 103 | 0,10 | 119,7 | Motivo figurativo (ave) |
| Chunku Chili | 028 | 99 | 0,10 | 124,6 | Variante de Chili |
| **Total** | — | **1704** | **1,68** | — | 4 variantes y 3 figurativos |

### Partición de clases

| Conjunto | Clases | Instancias | Instancias por clase | Uso |
|---|---|---:|---|---|
| Meta-entrenamiento (selección) | 16 clases base más frecuentes | 94 258 | 1708 a 12 331 | Ajustar parámetros |
| Meta-validación (selección) | Inti Pallay, Maki, Raki, Qenqo, Tanke Jakakuq | 5601 | 846 a 1633 | Elegir tasa de aprendizaje y nº de episodios |
| Meta-entrenamiento final | 21 clases base | 99 859 | 846 a 12 331 | Reentrenar con la configuración elegida |
| Meta-prueba | 7 iconografías minoritarias | 1704 | 99 a 396 | Evaluar en 600 episodios por escenario |

### Descarga

Las imágenes **no se redistribuyen** en este repositorio. Descárgalas desde el repositorio original: **https://data.mendeley.com/datasets/7vb89k93jn/1**

---

## Protocolo episódico y pruebas estadísticas

| Enunciado | Objetivo | Indicador | Técnica | Regla de decisión (α = 0,05) |
|---|---|---|---|---|
| **P1** (proposición) | OE1: diseñar el protocolo | Cumplimiento de 5 criterios | Lista de verificación | Se verifica si se cumplen los cinco criterios |
| **CE1** (criterio de éxito) | OE2: medir exactitud y F1-macro | Registros completos | Recuento | 16 200 registros sin valores faltantes |
| **HG** | OG: identificar el mejor algoritmo | Exactitud y F1-macro por episodio | Friedman (k = 3, n = 600) + Nemenyi, W de Kendall, Holm | Relation Networks con el mejor rango, separado por más de la diferencia crítica en los tres escenarios |
| **HE1** | OE3: variación de K = 1 a K = 5 | Exactitud por K; ganancia Δ = Acc(K=5) − Acc(K=1) | Page por algoritmo + Friedman/Nemenyi sobre Δ | Tendencia creciente en los tres y mayor Δ para Prototypical Networks |
| **HE2** | OE4: diferencias por iconografía | Exhaustividad por iconografía (≈ 429 episodios) | Friedman por iconografía + Holm (7 contrastes) | Relation Networks con mayor exhaustividad en al menos 4 de 7 |

### Criterios de verificación del protocolo (P1)

| Criterio | Evidencia |
|---|---|
| C1. Disjunción de clases | Cruce de identificadores de clase entre meta-entrenamiento y meta-prueba |
| C2. Sin fuga de información | Ningún episodio con recortes de la misma fotografía en soporte y consulta |
| C3. Suficiencia de ejemplos | Recuento de recortes válidos por iconografía (mínimo 20 y 2 fotos de origen) |
| C4. Reproducibilidad | Regeneración de episodios desde las semillas y comparación de listas |
| C5. Equidad de condiciones | Archivos de configuración que difieren solo en lo propio de cada algoritmo |

Además del valor *p* se reportan el coeficiente **W de Kendall** y la diferencia en puntos porcentuales; diferencias menores de **1 pp** se consideran prácticamente irrelevantes.

---

## Resultados esperados

> Esta sección se completará cuando se ejecuten los experimentos.

### Hipótesis de trabajo

- **HG:** existen diferencias significativas entre los tres algoritmos y **Relation Networks** alcanza la mayor exactitud y el mayor F1-macro.
- **HE1:** la exactitud aumenta de forma monótona con K y **Prototypical Networks** presenta la mayor ganancia de 1-shot a 5-shot.
- **HE2:** **Relation Networks** obtiene la mayor exhaustividad en la mayoría de las iconografías minoritarias.

### Referencia de la literatura (exactitud %, 5-way)

| Escenario | Algoritmo | 1-shot | 5-shot | Fuente |
|---|---|---|---|---|
| miniImageNet, Conv-4 | Matching Networks | 43,56 ± 0,84 | 55,31 ± 0,73 | Snell et al. (2017) |
| | Prototypical Networks | 49,42 ± 0,78 | **68,20 ± 0,66** | Snell et al. (2017) |
| | Relation Networks | **50,44 ± 0,82** | 65,32 ± 0,70 | Sung et al. (2018) |
| ICH-Benchmark, ResNet-12 | Matching Networks | 52,78 ± 0,60 | 71,23 ± 0,47 | Nie et al. (2026) |
| | Prototypical Networks | 54,12 ± 0,58 | 72,34 ± 0,46 | Nie et al. (2026) |
| | Relation Networks | **58,45 ± 0,54** | **76,89 ± 0,42** | Nie et al. (2026) |
| miniImageNet → CUB, ResNet-18 | Matching Networks | — | 53,07 ± 0,74 | Chen et al. (2019) |
| | Prototypical Networks | — | **62,02 ± 0,70** | Chen et al. (2019) |
| | Relation Networks | — | 57,71 ± 0,73 | Chen et al. (2019) |

### Tabla de resultados (por completar)

| Algoritmo | 1-shot Acc | 3-shot Acc | 5-shot Acc | F1-macro (5-shot) | Δ (5−1) |
|---|---|---|---|---|---|
| A1 Prototypical Networks | — | — | — | — | — |
| A2 Matching Networks | — | — | — | — | — |
| A3 Relation Networks | — | — | — | — | — |

Los registros por episodio, matrices de confusión, curvas de desempeño según K y diagramas de diferencia crítica se guardarán en la carpeta `results/`.

---

## Configuración experimental

| Elemento | Valor |
|---|---|
| Red base | ResNet50 con pesos de ImageNet; bloques iniciales congelados y último bloque residual ajustable |
| Entrada | Recorte con margen de 10 %, completado a cuadrado, 224 × 224 px, normalización ImageNet |
| Aumento de datos (solo meta-entrenamiento) | Recorte aleatorio (escala 0,8–1), rotación ±10°, brillo y contraste ±30 %; **sin volteo ni cambio de tono** |
| Episodio | 5-way; K = 1, 3 o 5; 15 consultas por clase; mismo K en entrenamiento y prueba |
| Optimizador | Adam; tasa de aprendizaje ∈ {1×10⁻⁴, 5×10⁻⁴, 1×10⁻³} |
| Presupuesto | Hasta 10 000 episodios; validación cada 500 sobre 300 episodios fijos; parada temprana tras 4 validaciones sin mejora |
| Semillas | 3 semillas de entrenamiento (S1, S2, S3); una lista fija de 600 episodios de prueba |
| Software | Python 3, PyTorch 2, torchvision, scikit-learn, SciPy |
| Hardware | Una GPU NVIDIA (modelo y versiones registradas en cada corrida) |

**Requisitos mínimos:** una GPU NVIDIA con soporte CUDA; el experimento completo equivale a 27 entrenamientos.

---

## Instalación

```bash
# Clonar el repositorio
git clone https://github.com/pablo78/tesis_seminario.git
cd tesis_seminario

# Crear entorno e instalar dependencias
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Verificar PyTorch y la GPU
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Paquetes principales: `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `scikit-posthocs`, `imagehash`, `pillow`, `matplotlib`.

---

## Uso

> Los scripts se agregarán conforme avance la fase experimental; los nombres siguientes son los previstos.

### Preparación del conjunto de datos (recortes, calidad y partición)

```bash
python prepare_dataset.py --data_dir data/CHINTEXDB-PERU28 --out_dir data/crops --margin 0.10 --min_side 32
python make_episodes.py --crops data/crops --n_way 5 --k_shot 1 3 5 --n_query 15 --n_episodes 600 --seed 2026
```

- Genera los recortes 224 × 224 y el registro de la fotografía de origen de cada uno.
- Guarda las listas de episodios anidados (K=1 ⊂ K=3 ⊂ K=5) en `episodes/`.

### Entrenamiento y evaluación (A1, A2, A3 × K × semillas)

```bash
python train_fsl.py --algo protonet --k_shot 5 --seed 1
python train_fsl.py --algo matchingnet --k_shot 5 --seed 1
python train_fsl.py --algo relationnet --k_shot 5 --seed 1
python evaluate.py --episodes episodes/test_600.json --out results/registros.csv
```

- `--algo`: `protonet`, `matchingnet` o `relationnet`.
- Cada fila del CSV corresponde a episodio × algoritmo × escenario × semilla.

### Análisis estadístico

```bash
python stats_analysis.py --input results/registros.csv --alpha 0.05
```

- Friedman + Nemenyi (HG, HE2), Page (HE1), corrección de Holm, W de Kendall e IC 95 %.

### Columnas de la ficha de registro

| Columna | Descripción |
|---|---|
| `episodio` | E001 a E600 |
| `algoritmo` | A1 (Prototypical), A2 (Matching), A3 (Relation) |
| `escenario` | K1, K3, K5 |
| `semilla` | S1, S2, S3 |
| `clases` | Códigos Ico_ de las cinco clases del episodio |
| `exactitud`, `f1_macro` | Métricas del episodio |
| `recall_Ico_XXX` | Exhaustividad por iconografía |
| `tiempo_s` | Tiempo de cómputo |

---

## Estructura del repositorio

```
tesis_seminario/
├── README.md                  # Este archivo
├── paperUsados/               # Artículos de referencia (PDF) citados en la tesis
├── docs/
│   └── Tesis_FSL_Chinchero.docx   # Documento del proyecto de tesis
├── prepare_dataset.py         # (previsto) Recortes, controles de calidad y partición
├── make_episodes.py           # (previsto) Generación de episodios con semillas fijas
├── train_fsl.py               # (previsto) Entrenamiento episódico de los tres algoritmos
├── evaluate.py                # (previsto) Evaluación sobre los 600 episodios comunes
├── stats_analysis.py          # (previsto) Friedman, Nemenyi, Page, Holm, W de Kendall
├── configs/                   # (previsto) Archivos de configuración por algoritmo
├── episodes/                  # (previsto) Listas de episodios de validación y prueba
├── results/                   # (previsto) Registros CSV, figuras y matrices de confusión
├── requirements.txt           # (previsto) Dependencias
└── LICENSE                    # (previsto) Licencia MIT del código
```

---

## Ética y gobernanza de datos

- **Fuente de datos:** CHINTEXDB-PERU28, publicado por la Universidad Nacional de San Antonio Abad del Cusco y la Universidad de Lima con licencia **CC BY-NC 4.0** (uso no comercial y con atribución).
- **Consentimiento y privacidad:** los autores del conjunto de datos declaran que cada fotografía se tomó con el consentimiento de los dueños de las prendas y que no contiene datos personales.
- **No redistribución:** este repositorio no incluye las imágenes; se remite al repositorio original.
- **Patrimonio cultural inmaterial:** las iconografías pertenecen a la comunidad de Chinchero; sus nombres y significados se toman de la fuente original y los resultados no se orientan a reproducir comercialmente los diseños, en línea con la Convención de la UNESCO (2003) y su Recomendación sobre la ética de la IA (2022).
- **Transparencia:** el código, las semillas y las listas de episodios se publicarán para que los resultados puedan auditarse. El uso de herramientas de IA en la redacción se declara en el documento de tesis.

---

## Licencia

- **Código:** MIT.
- **Datos:** CHINTEXDB-PERU28 se rige por su licencia original **CC BY-NC 4.0**; cítese a Farfan Enriquez et al. (2026).

---

## Cita

```bibtex
@mastersthesis{lamadrid2026fslchinchero,
  author  = {La Madrid Rojas, Pablo Cesar},
  title   = {Evaluación comparativa de algoritmos de aprendizaje de pocas muestras (Few-Shot Learning) para el reconocimiento de iconografías textiles minoritarias de Chinchero, Cusco},
  school  = {Universidad Nacional Mayor de San Marcos},
  address = {Lima, Perú},
  year    = {2026},
  type    = {Tesis de maestría}
}

@article{farfan2026chintexdb,
  author  = {Farfan Enriquez, G. and Ancco Peralta, R. and Escobedo C{\'a}rdenas, E. J. and Nina Hanco, H. and Enciso Rodas, L. and Montoya Cubas, C. F.},
  title   = {CHINTEXDB-PERU28: A unique dataset of traditional textile iconographies from Chinchero, Peru for cultural preservation and image recognition},
  journal = {Data in Brief},
  volume  = {66},
  pages   = {112835},
  year    = {2026}
}
```

**Contacto:** Pablo Cesar La Madrid Rojas · [GitHub @pablo78](https://github.com/pablo78)
