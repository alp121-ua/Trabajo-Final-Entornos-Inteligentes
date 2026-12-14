# Detección de episodios de bloqueo de la marcha (FoG) mediante vídeo

Trabajo 15 de la asignatura Entornos Inteligentes (Universidad de Alicante). Autores: Alejandro López Payá e Izan Cuesta Corbí.

El objetivo es localizar en el tiempo los episodios de bloqueo de la marcha (*freezing of gait*, FoG) de pacientes con Parkinson a partir de vídeo, diferenciarlos de las paradas normales, estudiar cómo afectan las oclusiones, los cambios de perspectiva y la variabilidad entre personas, y discutir su uso en una "casa que cuida".

> **Para ver los resultados sin instalar ni ejecutar nada:** abre `demo/index.html` en el navegador (ver la sección 9).
>
> **Para ejecutar los cuadernos 05 y 06 sin descargar el dataset:** el repositorio incluye en `data/` el subconjunto necesario, unos 100 MB (ver la sección 1).

---

## 1. Instalación y ejecución

**Requisitos.** Python 3.11 (es la versión con la que se ha probado) y unos 6 GB libres para el dataset. Una GPU con CUDA es opcional: solo acelera el Notebook 3 (extracción de pose).

**1. Entorno.**

```
git clone https://github.com/alp121-ua/Trabajo-Final-Entornos-Inteligentes.git
cd Trabajo-Final-Entornos-Inteligentes
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux y macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

`requirements.txt` incluye todo lo que usan los seis cuadernos. Para PyTorch con GPU hay que instalar antes la versión de CUDA que corresponda desde la web de PyTorch; sin GPU funciona igual, más despacio. `ultralytics` descarga los pesos `yolov8n-pose.pt` la primera vez si no están en la carpeta.

**2. Datos.** Hay dos formas de trabajar, según lo que se quiera ejecutar:

- **Solo los cuadernos 05 y 06 (la más rápida).** No hay que descargar nada: el repositorio incluye en `data/` lo mínimo para ejecutarlos (unos 100 MB). Son los esqueletos (`pose/`), las etiquetas (`labels/`), las tablas de `inventario/`, las variables de las ventanas (`processed/features/`) y los resultados del 05 (`processed/resultados/`). No incluye vídeos, IMU ni imágenes de las personas.
- **Todo el flujo desde cero (01 a 06).** Hay que descargar el dataset de figshare ([doi:10.6084/m9.figshare.14984667](https://doi.org/10.6084/m9.figshare.14984667), licencia CC0) y descomprimirlo en `data/`, de forma que existan:

```
data/PDFEinfo.csv
data/IMU/       (SUBxx_n.txt)
data/Videos/    (PDFExx_n.mp4, unos 4,8 GB)
```

Los cuadernos 01 a 04 necesitan el dataset completo. Al ejecutarlos reescriben lo que ya hay en `data/`.

**3. Cuadernos.** Se abren en VS Code (con las extensiones de Python y Jupyter, eligiendo el kernel `.venv`) o con `pip install jupyterlab` y `jupyter lab`. Hay que lanzarlos desde la carpeta raíz del proyecto, porque todas las rutas son relativas, y ejecutarlos en orden del 01 al 06 (ver la sección 3). El 06 carga funciones del 04, así que ambos deben estar en la misma carpeta.

| Cuaderno | Tiempo aproximado |
|---|---|
| 01, 02 | pocos minutos cada uno |
| 03 | es el más lento (procesa los 71 vídeos). Con GPU son unos 10 a 20 s por sesión (unos 64 fps), es decir, de 12 a 24 minutos en total; sin GPU tarda bastante más. Se puede reanudar si se interrumpe |
| 04 | unos minutos (calcular las características de las 71 sesiones tarda menos de 1 minuto; la galería de revisión es lo más lento) |
| 05 | de 30 a 60 minutos con la configuración completa; con `CFG["RAPIDO"] = True` baja a 10 o 15 |
| 06 | de 1 a 2 minutos |

Las semillas están fijadas, así que repetir el 05 da resultados casi idénticos (puede haber diferencias mínimas según la versión de las librerías).

---

## 2. Cómo funciona el sistema

![Flujo del sistema](demo/esquema.png)

La **entrada** es el vídeo de una cámara fija y la **salida** es una lista de episodios de FoG, cada uno con su inicio y su fin. Los pasos son:

1. **Vídeo.** Sesiones de 120 s (1280x720, unos 30 fps) de pacientes con Parkinson haciendo una tarea de giro en el sitio.
2. **Esqueleto.** YOLOv8n-pose extrae los 17 puntos de hasta 3 personas por fotograma (Notebook 3).
3. **Paciente.** En el plano aparece también un acompañante. Se numeran las personas y se elige al paciente con una propuesta automática más una revisión manual (Notebook 4).
4. **Ventanas.** Se calculan ventanas de 2 s con paso de 1 s. Cada una resume el movimiento de las piernas en 27 variables (velocidad de tobillos, inmovilidad, longitud de paso, rango de rodilla, simetría, *Freeze Index* espectral...).
5. **Modelo.** Un clasificador (XGBoost) no responde "FoG sí o no": da una **probabilidad de FoG por ventana**. Cada paciente se predice con un modelo que no lo ha visto al entrenar (Notebook 5).
6. **Decisión.** Se suaviza la probabilidad con una media móvil de 3 ventanas, se aplica el umbral que el modelo eligió en validación y se fusionan las ventanas positivas contiguas.
7. **Episodios.** Cada intervalo fusionado es un episodio detectado, que se compara con los episodios anotados por los especialistas (Notebook 6):
   - un episodio real es **Detectado** si algún intervalo lo solapa, y **Perdido** si no;
   - una alerta es un **Acierto** si solapa con un episodio real, y una **Falsa alarma** si no.

---

## 3. Flujo de los cuadernos

```
data/PDFEinfo.csv + data/IMU/ + data/Videos/                     (dataset original)
        |
        v   01_exploracion_dataset
        |   inventario: empareja metadatos, anotaciones, vídeos e IMU por sesión
        |   --> data/inventario/*.csv
        v   02_etiquetas_por_frame
        |   convierte los intervalos de FoG en una etiqueta 0/1 por fotograma y la valida con el IMU
        |   --> data/labels/*.npy, data/inventario/episodios_fog_corregidos.csv
        v   03_extraccion_pose
        |   esqueleto de hasta 3 personas por fotograma con YOLOv8n-pose
        |   --> data/pose/*.npz
        v   04_tracking_y_extraccion_caracteristicas
        |   seguimiento, elección del paciente, ventanas de 2 s y 27 variables
        |   --> data/processed/features/*, data/inventario/seleccion_paciente_final.csv
        v   05_evaluacion_modelos_fog
        |   validación por paciente de 196 combinaciones de modelo y variables
        |   --> data/processed/resultados/* (predicciones fuera de muestra en oof_top5.csv)
        v   06_demo_y_casa_que_cuida
            episodios detectados, demo(sesion), política de alertas, vídeos, informe HTML
            --> demo/
```

| Cuaderno | Qué hace | Salida principal |
|---|---|---|
| `01_exploracion_dataset` | Lee los metadatos y las anotaciones, inventaría vídeos e IMU y los empareja por sesión. Hay 77 filas de metadatos y 71 sesiones utilizables. | `data/inventario/` (`sesiones.csv`, `episodios_fog.csv`, `videos.csv`, `imu.csv`) |
| `02_etiquetas_por_frame` | Convierte los intervalos de FoG en etiquetas por fotograma, corrige el intervalo inválido de `PDFE05_2` y valida contra el IMU. | `data/labels/*.npy`, `episodios_fog_corregidos.csv` |
| `03_extraccion_pose` | Extrae el esqueleto con YOLOv8n-pose y guarda hasta 3 personas por fotograma (1 de cada 2 fotogramas, unos 15 fps). | `data/pose/*.npz` |
| `04_tracking_y_extraccion_caracteristicas` | Secciones 1 a 5: funciones de seguimiento (algoritmo húngaro), corrección izquierda/derecha, normalización por altura y ventaneo. Sección 6: elige al paciente (propuesta automática con el IMU, galería de revisión y diccionario `OVERRIDE`). Sección 7: regenera las ventanas. | `data/processed/features/`, `seleccion_paciente_final.csv` |
| `05_evaluacion_modelos_fog` | Exploración y evaluación con validación cruzada por paciente: 17 modelos tabulares y 11 profundos, con varias formas de normalizar y de añadir contexto, en dos escenarios. Incluye FoG frente a parada normal, métricas por episodio, suavizado, variabilidad por paciente, oclusión (proxy) y variables más importantes. | `data/processed/resultados/` |
| `06_demo_y_casa_que_cuida` | Convierte las probabilidades en episodios, ofrece `demo(sesion)` con un selector de sesión, mide la política de alertas y la variabilidad por paciente, genera los vídeos y el informe HTML, y discute el uso en una casa que cuida. | `demo/` |

---

## 4. Estructura del repositorio

```
.
├── 01_exploracion_dataset.ipynb
├── 02_etiquetas_por_frame.ipynb
├── 03_extraccion_pose.ipynb
├── 04_tracking_y_extraccion_caracteristicas.ipynb
├── 05_evaluacion_modelos_fog.ipynb
├── 06_demo_y_casa_que_cuida.ipynb
├── requirements.txt
├── README.md
├── poster_fog_icc_alp_ei.pdf  póster A3 del trabajo
├── demo/                    resultados listos para ver (abrir demo/index.html)
└── data/                    subconjunto mínimo para ejecutar los cuadernos 05 y 06 (ver sección 1)
    ├── inventario/                     tablas de inventario y selección del paciente (CSV)
    ├── labels/                         etiqueta 0/1 por fotograma (<sesión>.npy)
    ├── pose/                           esqueletos (<sesión>.npz), solo coordenadas
    └── processed/
        ├── features/                   ventanas y secuencias para los modelos
        └── resultados/                 salidas del Notebook 5 (CSV y JSON)

No se incluyen (están en `.gitignore`): `data/PDFEinfo.csv`, `data/IMU/` y `data/Videos/` (dataset original, descargable de figshare), las galerías de revisión con fotogramas (`data/inventario/*.png`) y las figuras de `data/processed/resultados/figs/`, que se regeneran al ejecutar los cuadernos.
```

---

## 5. Datos

El dataset es *A Public Data Set of Videos, Inertial Measurement Unit, and Clinical Scales of Freezing of Gait in Individuals With Parkinson's Disease During a Turning-In-Place Task* (De Souza et al., 2022, [Frontiers in Neuroscience 16:832463](https://doi.org/10.3389/fnins.2022.832463)). Contiene 35 pacientes con Parkinson y FoG, hasta tres sesiones cada uno, con vídeo de las extremidades inferiores, un IMU en la tibia del lado más afectado (128 Hz) y los episodios de FoG anotados a partir del vídeo por dos especialistas.

Tras el inventario del Notebook 1 quedan 71 sesiones utilizables, 42 de ellas con FoG y 173 episodios anotados, repartidos entre 26 pacientes. De ellos, 24 tienen alguna ventana de FoG en las sesiones analizadas. El vídeo y el IMU están sincronizados (desfase 0, comprobado en el Notebook 2). Una ventana se etiqueta como FoG si al menos la mitad de sus fotogramas lo son.

---

## 6. Resultados

Se analizan 70 de las 71 sesiones: `PDFE03_3` se excluye porque el encuadre solo deja ver las piernas y YOLO no detecta a la persona. Quedan 7737 ventanas de 35 pacientes, con 1481 ventanas de FoG (19,1 %). En 7 sesiones se corrigió a mano la elección del paciente.

La evaluación se hace con validación cruzada de 5 pliegues separada por paciente (ningún paciente está a la vez en entrenamiento y test), en dos escenarios:

- **`todas`**: todas las sesiones. Siete sesiones de tres pacientes (PDFE01, PDFE07, PDFE19) tienen FoG casi continuo y aportan el 54 % de las ventanas de FoG, así que inflan las métricas.
- **`episodicas`**: se excluyen esas siete sesiones. Es el escenario más fiable para episodios discretos y es el que debe citarse como resultado principal.

| Escenario | Mejor modelo | AP | AUC | AUC en paradas |
|---|---|---|---|---|
| `todas` | XGBoost con variables de contexto | 0,85 | 0,94 | 0,90 |
| `episodicas` | XGBoost con variables base | 0,46 | 0,86 | 0,77 |

"AUC en paradas" es el AUC restringido a ventanas casi inmóviles, es decir, FoG frente a parada normal. Las diferencias entre los mejores modelos son pequeñas, así que la elección del primero no es crítica. Normalizar las variables por sesión o por paciente empeora los resultados, y los modelos tabulares simples igualan o superan a los profundos con este volumen de datos.

**Por episodio** (modelo del escenario `episodicas`, Notebook 6, 63 sesiones, 159 episodios reales, 1,94 horas de vídeo evaluadas):

| Duración mínima para avisar | Recall de episodios | Falsas alarmas por hora |
|---|---|---|
| sin mínimo | 0,46 | 27 |
| 3 s | 0,40 | 19 |
| 4 s | 0,34 | 12 |
| 6 s | 0,16 | 4 |
| 8 s | 0,13 | 1,5 |
| 10 s | 0,09 | 1,0 |

Por paciente, el AUC mediano es 0,80 (mínimo 0,53, máximo 0,95) y en 5 de los 21 pacientes con FoG no se detecta ningún episodio. Las cifras son las de la última ejecución y pueden moverse algo si se repite el entrenamiento.

---

## 7. Limitaciones

- **El IMU interviene en la selección del paciente.** Se usó para decidir quién es el paciente entre varias personas, y también para validar las etiquetas. En una casa real no habría IMU, así que habría que identificar al residente de otra forma (registro inicial, apariencia o zona habitual).
- **Selección parcialmente manual.** Se corrigieron a mano 7 sesiones tras revisar las galerías (dos de ellas con dudas, `PDFE24_1` y `PDFE27_3`) y una sesión se excluyó por encuadre.
- **Poca población.** Son 35 pacientes, de los cuales 26 tienen FoG anotado (24 con alguna ventana de FoG en las sesiones analizadas), y el rendimiento por paciente varía mucho.
- **Una sola tarea y un solo encuadre.** Todas las grabaciones son del mismo giro en el sitio, con cámara frontal casi constante.
- **Episodios cortos.** Los episodios de menos de 2 s se detectan peor y con más retraso.
- **Falsas alarmas.** Incluso con una duración mínima quedan varias por hora de observación. El sistema sirve mejor como registro y apoyo que como alarma automática.
- **Perspectiva y oclusión.** Los pies se ven en el 99,7 % de las ventanas y el encuadre es casi siempre el mismo, por lo que no se ha podido medir el efecto de cambios de perspectiva ni de oclusiones. Estos puntos solo se discuten.
- **Normalización y tiempo real.** Las variables de contexto solo miran hacia atrás, así que son válidas en tiempo real. En cambio, la normalización por sesión o por paciente usa la mediana de toda la sesión, y un sistema real tendría que estimar esa referencia con una calibración inicial. Esos modelos empeoraron los resultados y la demostración usa solo variables base.

---

## 8. Uso en una casa que cuida

Resumen de la propuesta, desarrollada en el Notebook 6 y visible en `demo/index.html`:

- Una cámara fija por estancia de paso. El procesado se haría en un dispositivo local y solo se guardaría el esqueleto, no la imagen.
- **Registro diario** de episodios (número, duración y momento) para el seguimiento clínico.
- **Alerta al cuidador** solo cuando el episodio supera una duración mínima, según el compromiso de la tabla de la sección 6.
- **Apoyo al paciente** (luz o sonido rítmico) al detectar un bloqueo, a evaluar con baja latencia.

Antes de llevarlo a una casa real habría que resolver la identificación del residente, la validación con otras cámaras y habitaciones, el tratamiento de oclusiones y la calibración por persona.

---

## 9. Carpeta `demo/`: los resultados, listos para ver

Esta carpeta existe para que se puedan revisar los resultados **sin instalar nada, sin descargar el dataset y sin ejecutar los cuadernos**. Basta con abrir `demo/index.html` con doble clic en cualquier navegador.

**Por qué se ha hecho así.**
- Reproducir el trabajo desde cero exige descargar unos 4,8 GB de vídeo, extraer la pose (lo más lento) y entrenar modelos durante cerca de una hora. Eso no es razonable para quien solo quiere ver qué hace el sistema.
- Los vídeos originales no se redistribuyen en el repositorio. La carpeta `demo/` solo contiene **esqueletos dibujados sobre fondo neutro** y gráficas, sin ningún píxel del vídeo original, así que no se ve a nadie.
- La página es un único HTML autocontenido (sin servidor, sin Jupyter y sin conexión a internet) y pesa unos 8 MB en total.
- Todo sale de las mismas predicciones fuera de muestra que se usan en la sección 6, por lo que es coherente con los números de este README.

**Qué contiene.**

```
demo/
├── index.html                       informe para abrir con doble clic
├── esquema.png                      flujo del sistema (la figura de la sección 2)
├── politica_alertas.png / .csv      recall y falsas alarmas según la duración mínima para avisar
├── variabilidad_pacientes.png / .csv    AUC y recall por paciente
├── episodios_detectados.csv         todos los episodios reales y las alertas, con su resultado
├── resumen_por_sesion.csv           una fila por sesión
├── lineas_temporales/<sesion>.png   una línea temporal por cada una de las 63 sesiones
└── casos/<sesion>/                  video.mp4, linea_temporal.png y eventos.csv de cada caso
```

**Qué se ve en `index.html`.** El esquema del sistema, los resultados globales, la política de alertas, seis casos con vídeo, un menú para consultar la línea temporal y la tabla de eventos de cualquiera de las 63 sesiones, la variabilidad entre pacientes y las limitaciones. En todas las figuras, el rojo son los episodios anotados por los especialistas y el azul los detectados por el modelo.

**Los seis casos se eligieron por una regla, no a mano**, y por eso incluyen fallos: dos con buena detección (`PDFE33_1`, `PDFE02_1`), dos con mala detección (`PDFE05_1`, `PDFE30_1`) y dos sin FoG real (`PDFE17_1`, con 6 falsas alarmas, y `PDFE06_2`, sin errores).

**Cómo se regenera.** Ejecutando el Notebook 6, que funciona con los datos incluidos en el repositorio (no hace falta el dataset) y tarda de 1 a 2 minutos. La función `demo("PDFE33_1")` muestra en el propio cuaderno el caso analizado, su línea temporal, la tabla de eventos y el vídeo del esqueleto.

---

## 10. Privacidad

Los vídeos originales muestran a personas reales, pero el encuadre solo recoge de la cintura para abajo (no hay rostros) y el dataset se distribuye con licencia CC0. Aun así, el repositorio no redistribuye ningún vídeo ni las galerías de revisión (`data/inventario/seleccion_paciente_p*.png`, que están en `.gitignore`); de `data/` solo se incluyen coordenadas de esqueleto y tablas. La carpeta `demo/` contiene solo esqueletos dibujados sobre fondo neutro y gráficas.

Sí aparecen unos pocos fotogramas de ejemplo, siempre de las piernas y sin rostros, en las salidas de los cuadernos 02 y 03 y en el póster. Si se reutilizan fuera de este trabajo, conviene sustituirlos por los esqueletos de `demo/`.
