# Detección de episodios de bloqueo de la marcha (FoG) mediante vídeo

Trabajo 15 de la asignatura Entornos Inteligentes (Universidad de Alicante).

El objetivo es localizar en el tiempo los episodios de bloqueo de la marcha (*freezing of gait*, FoG) de pacientes con Parkinson a partir de vídeo, diferenciarlos de las paradas normales, estudiar cómo afectan las oclusiones, los cambios de perspectiva y la variabilidad entre personas, y discutir su uso en una "casa que cuida".

Este repositorio contiene los cuadernos Jupyter del análisis completo, de los datos en bruto a la demostración. No contiene los datos (ver más abajo).

---

## 1. Qué se ha hecho

1. **Datos.** Se usa un dataset de pacientes con Parkinson con vídeo (cámara fija, 1280x720, unos 30 fps, 120 s por sesión), señales IMU (128 Hz) y anotaciones de los episodios de FoG. Hay 71 sesiones de 35 pacientes, con 42 sesiones con FoG y 173 episodios anotados.
2. **Etiquetas por fotograma.** Los intervalos de FoG en segundos se convierten en una etiqueta 0/1 por fotograma y se validan contra la columna `Freezing event [flag]` del IMU. El vídeo y el IMU están sincronizados (desfase 0).
3. **Pose.** Se extrae el esqueleto de 17 puntos con YOLOv8n-pose (hasta 3 personas por fotograma, 1 de cada 2 fotogramas, unos 15 fps).
4. **Selección del paciente.** En el encuadre aparece también un acompañante (el monitor) y el paciente suele verse recortado de cintura para abajo. Se numeran los candidatos y se elige al paciente con una propuesta automática (correlación con el IMU, velocidad de tobillos y recorrido horizontal) más una revisión visual y correcciones manuales.
5. **Características.** Se normalizan las coordenadas por la altura del cuerpo y se calculan ventanas de 2 s con paso de 1 s. Cada ventana tiene 27 variables (velocidad y aceleración de tobillos, inmovilidad, longitud de paso, ángulo y rango de rodilla, simetría, *Freeze Index* espectral, etc.) y una secuencia de 30 pasos para los modelos profundos. Una ventana se etiqueta como FoG si al menos la mitad de sus fotogramas lo son.
6. **Evaluación.** Validación cruzada de 5 pliegues **separada por paciente** (ningún paciente está a la vez en entrenamiento y test). Se miden métricas por ventana y por episodio, FoG frente a parada normal, variabilidad por paciente y suavizado. El Notebook 5 compara 196 combinaciones de modelo y conjunto de variables.
7. **Demostración.** Línea temporal de episodios reales y detectados, vídeo con el esqueleto sobre fondo neutro y análisis de una política de alertas.

---

## 2. Estructura del repositorio

```
.
├── 01_exploracion_dataset.ipynb
├── 02_etiquetas_por_frame.ipynb
├── 03_extraccion_pose.ipynb
├── 04_tracking_y_extraccion_caracteristicas.ipynb
├── 04b_seleccion_paciente_y_features.ipynb
├── 05_evaluacion_modelos_fog.ipynb
├── 06_demo_y_casa_que_cuida.ipynb
├── archivo_antiguo/                                           (versiones anteriores, solo historial)
├── yolov8n-pose.pt                                            (pesos de la pose)
├── requirements.txt
└── data/                                                      (no incluido en el repositorio)
    ├── PDFEinfo.csv            metadatos clínicos y anotaciones de FoG
    ├── IMU/                    señales IMU (SUBxx_n.txt)
    ├── Videos/                 vídeos (PDFExx_n.mp4)
    ├── inventario/             tablas de inventario, selección del paciente y galerías
    ├── labels/                 etiqueta 0/1 por fotograma (<sesión>.npy)
    ├── pose/                   esqueletos (<sesión>.npz)
    └── processed/
        ├── features/           ventanas y secuencias para los modelos
        ├── resultados/         salidas del Notebook 5
        └── demo/               salidas del Notebook 6
```

La carpeta `data/` está en el `.gitignore`: los datos hay que colocarlos a mano (ver sección 4).

---

## 3. Los cuadernos, en orden

| Cuaderno | Qué hace | Salida principal |
|---|---|---|
| `01_exploracion_dataset` | Lee metadatos y anotaciones, inventaría vídeos e IMU y los empareja por sesión. | `data/inventario/` (`sesiones.csv`, `episodios_fog.csv`, `videos.csv`, `imu.csv`) |
| `02_etiquetas_por_frame` | Convierte los intervalos de FoG en etiquetas por fotograma, corrige el intervalo inválido de `PDFE05_2` y valida contra el IMU. | `data/labels/*.npy`, `episodios_fog_corregidos.csv` |
| `03_extraccion_pose` | Extrae el esqueleto con YOLOv8n-pose y guarda hasta 3 personas por fotograma. Es el paso más lento y se puede reanudar. | `data/pose/*.npz` |
| `04_tracking_y_extraccion_caracteristicas` | Define las funciones de seguimiento, limpieza, normalización y ventaneo. Se usa como biblioteca desde 04b y 06. | funciones (no se ejecuta entero) |
| `04b_seleccion_paciente_y_features` | Elige al paciente entre los candidatos (propuesta automática, galería de revisión y diccionario `OVERRIDE`) y regenera las ventanas y características. | `data/processed/features/`, `seleccion_paciente_final.csv` |
| `05_evaluacion_modelos_fog` | Exploración de los datos y evaluación con validación por paciente: barrido de 17 modelos tabulares y 11 profundos, con varias formas de normalizar y de añadir contexto, en dos escenarios. Incluye FoG frente a parada normal, eventos, suavizado, variabilidad por paciente, oclusión (proxy) y variables más importantes. | `data/processed/resultados/` |
| `06_demo_y_casa_que_cuida` | Convierte las predicciones en episodios, mide la política de alertas, la variabilidad por paciente y genera los vídeos de demostración. | `data/processed/demo/` |

**Nota sobre `archivo_antiguo/`.** Contiene las versiones anteriores de algunos cuadernos y los resultados de la primera evaluación. La primera versión del Notebook 4 tenía dos fallos: etiquetas mal alineadas (salían 0 ventanas de FoG) y una regla de selección del paciente que elegía al monitor. Se conserva solo como historial y ningún cuaderno actual la usa. El Notebook 5 actual reúne lo que antes estaba en dos cuadernos (una primera evaluación y un barrido de modelos).

### Orden de ejecución

```
01 -> 02 -> 03 -> 04b -> 05 -> 06
```

El Notebook 4 no se ejecuta entero: debe estar en la misma carpeta porque 04b y 06 cargan sus funciones. Los tiempos dependen del equipo. El 03 es lo más lento (conviene tener GPU), el 04b tarda unos minutos y el 05 tarda de 30 a 60 minutos con la configuración completa (con `CFG["RAPIDO"] = True` baja a 10 o 15).

En 04b, tras ejecutar la galería, hay que revisar las imágenes `data/inventario/seleccion_paciente_p*.png` y rellenar el diccionario `OVERRIDE` con las sesiones en las que la propuesta no coincide con el paciente (descalzo y con el sensor negro en el tobillo). Después se ejecutan las celdas de regeneración de características.

---

## 4. Datos y entorno

**Datos.** El dataset (vídeos, IMU y `PDFEinfo.csv`) no está en el repositorio. Hay que descomprimirlo en `data/` de forma que existan `data/IMU/`, `data/Videos/` y `data/PDFEinfo.csv`. Los vídeos ocupan unos 4,8 GB. Referencia del dataset: completar con la que indique la asignatura.

**Privacidad.** Los vídeos muestran a personas reales. Las galerías de `data/inventario/seleccion_paciente_p*.png` y los fotogramas de `04b` son solo para revisar la selección y no deben usarse en el póster ni en la memoria. Los vídeos de `data/processed/demo/` solo contienen el esqueleto.

**Entorno.**

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

`ultralytics` descarga los pesos de YOLO la primera vez si no está `yolov8n-pose.pt`. Para PyTorch con GPU hay que instalar la versión de CUDA adecuada desde la web de PyTorch. El Notebook 5 funciona sin GPU, aunque los modelos profundos tardan más. LightGBM, XGBoost y CatBoost son opcionales: si faltan, se omiten esos modelos.

---

## 5. Resultados (última ejecución)

Se analizan 70 de las 71 sesiones: `PDFE03_3` se excluye porque el encuadre solo deja ver las piernas y YOLO no detecta a la persona. Quedan 7737 ventanas de 35 pacientes, con 1481 ventanas de FoG (19,1 %). En 7 sesiones se corrigió a mano la elección del paciente.

La evaluación se hace con validación cruzada por paciente en dos escenarios:

- **`todas`**: todas las sesiones. Siete sesiones de tres pacientes (PDFE01, PDFE07, PDFE19) tienen FoG casi continuo y aportan el 54 % de las ventanas de FoG, así que inflan las métricas.
- **`episodicas`**: se excluyen esas siete sesiones. Es el escenario más fiable para episodios discretos y es el que debe citarse como resultado principal.

| Escenario | Mejor modelo | AP | AUC | AUC en paradas |
|---|---|---|---|---|
| `todas` | XGBoost con variables de contexto | 0,85 | 0,94 | 0,90 |
| `episodicas` | XGBoost con variables base | 0,46 | 0,86 | 0,77 |

"AUC en paradas" es el AUC restringido a ventanas casi inmóviles, es decir, FoG frente a parada normal. Las diferencias entre los mejores modelos son pequeñas, así que la elección del primero no es crítica. Normalizar las variables por sesión o por paciente empeora los resultados. Los modelos tabulares simples igualan o superan a los profundos con este volumen de datos.

**Por episodio** (modelo del escenario `episodicas`, Notebook 6):

| Duración mínima para avisar | Recall de episodios | Falsas alarmas por hora |
|---|---|---|
| sin mínimo | 0,46 | 27 |
| 4 s | 0,34 | 12 |
| 6 s | 0,16 | 4 |

Por paciente, el AUC mediano es 0,80 (mínimo 0,53, máximo 0,95) y en 5 de los 21 pacientes con FoG no se detecta ningún episodio. Cifras de la última ejecución: pueden cambiar algo si se repite el entrenamiento.

---

## 6. Limitaciones

- **El IMU interviene en la selección del paciente.** Se usó para decidir quién es el paciente entre varias personas, y también para validar las etiquetas. En una casa real no habría IMU, así que habría que identificar al residente de otra forma (registro inicial, apariencia o zona habitual).
- **Selección parcialmente manual.** Se corrigieron a mano 7 sesiones tras revisar las galerías, y una sesión se excluyó por encuadre.
- **Poca población.** Son 35 pacientes, de los cuales unos 24 tienen FoG, y el rendimiento por paciente varía mucho.
- **Episodios cortos.** Los episodios de menos de 2 s se detectan peor y con más retraso.
- **Falsas alarmas.** Incluso con una duración mínima quedan varias por hora de observación. El sistema sirve mejor como registro y apoyo que como alarma automática.
- **Perspectiva y oclusión.** El dataset tiene un encuadre frontal casi constante y los pies se ven en el 99,7 % de las ventanas, por lo que no se ha podido medir el efecto de cambios de perspectiva ni de oclusiones. Estos puntos solo se discuten.
- **Normalización y tiempo real.** Las variables de contexto solo miran hacia atrás, así que son válidas en tiempo real. En cambio, la normalización por sesión o por paciente usa la mediana de toda la sesión, y un sistema real tendría que estimar esa referencia con una calibración inicial. Los modelos con normalización empeoraron los resultados y la demostración usa solo variables base.

---

## 7. Uso en una casa que cuida

Resumen de la propuesta, desarrollada en el Notebook 6:

- Una cámara fija por estancia de paso. El procesado se haría en un dispositivo local y solo se guardaría el esqueleto, no la imagen.
- **Registro diario** de episodios (número, duración y momento) para el seguimiento clínico.
- **Alerta al cuidador** solo cuando el episodio supera una duración mínima, según el compromiso de la tabla de la sección 5.
- **Apoyo al paciente** (luz o sonido rítmico) al detectar un bloqueo, a evaluar con baja latencia.

Antes de llevarlo a una casa real habría que resolver la identificación del residente, la validación con otras cámaras y habitaciones, el tratamiento de oclusiones y la calibración por persona.
