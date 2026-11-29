# Sistema automatizado de inspección de productos agrícolas
Proyecto de **Cálculo Integral**: áreas y volúmenes aplicados a la visión por computador.

**Misión.** Aplicar el cálculo integral al análisis de frutas a partir de fotografías: construir modelos matemáticos de su contorno y, con integrales definidas, sumas de Riemann y el método de discos, estimar su tamaño, su volumen y el área de sus daños, para relacionar lo aprendido en clase con la selección y clasificación de productos agrícolas en Colombia.

**Visión.** Ser una herramienta educativa que muestre cómo el cálculo integral, el procesamiento digital de imágenes y la inteligencia artificial pueden apoyar la clasificación de frutas y ayudar a reducir las pérdidas que ocurren entre la cosecha y el consumo. (Alcance educativo y matemático: no certifica la calidad de los alimentos ni reemplaza la inspección de las entidades encargadas.)

La cámara observa la fruta y el programa calcula:

| Magnitud | Concepto de Cálculo Integral | Fórmula |
|---|---|---|
| Área de la silueta | Área entre curvas | A = ∫ₐᵇ [f(x) − g(x)] dx |
| Volumen | Sólido de revolución, método de discos | V = π ∫ₐᵇ r(x)² dx, con r(x) = [f(x) − g(x)]/2 |
| Largo de un producto curvo (banano) | Longitud de arco del eje c(x) = [f(x) + g(x)]/2 | L = ∫ₐᵇ √(1 + c′(x)²) dx |
| Volumen de un producto curvo | Discos perpendiculares al eje curvo | V = π ∫ r⊥(s)² ds = π ∫ₐᵇ r⊥(x)² √(1 + c′(x)²) dx |
| Cálculo con píxeles | Suma de Riemann (Δx = 1 píxel) | A ≈ Σ [f(xᵢ) − g(xᵢ)] Δx |
| Área dañada | Suma doble de Riemann (cada píxel = (1/k)² cm²) | A_daño ≈ Σ ΔA |
| Comprobación de área y volumen | Teorema de Fubini (el orden de integración no cambia el resultado) | ∬_R F dA = ∫[∫F dy]dx = ∫[∫F dx]dy |

Con eso clasifica el producto como **BUENO / REGULAR / INMADURO / DESCARTE** y asigna un calibre. En manzana, banano, naranja, limón y mango, una **red neuronal** entrenada con fotos reales decide el estado junto con el daño medido (ver *El estado: red neuronal + daño medido*). Si la fruta está **partida a la mitad**, otra red reconoce la cara del corte (qué fruta es; manzana o pera, también por el **centroide** del corte) y dice si está **mala por dentro** (ver *Fruta partida*).

**Productos incluidos** (`productos.py`): **solo frutas** de la **tabla de colores** (ver abajo). Las verduras de la tabla, el tomate y el aguacate se quitaron.
- Frutas: naranja, limón (amarillo o lima verde), manzana roja, manzana verde/amarilla, mango, **banano** y **pera**.
- *Genérico* para cualquier otro producto: mide área, volumen y daño sin evaluar madurez.

Todo es **automático**:
- **Detección en cualquier lugar**: no hace falta recuadro guía ni hoja blanca. El programa aprende los colores del fondo a partir del borde de la imagen y elige la región que más parece un producto (tamaño razonable, forma compacta o alargada pero gruesa, que no toque el borde). Ignora sombras, lápices y objetos cortados.
- **Reconocimiento del producto** (ver abajo), con votación entre cuadros para que no salte. Si ningún perfil coincide, usa *Genérico*. Se puede elegir a mano.
- **Captura automática**: cuando el producto se queda quieto ~1 s se guarda la captura y la lámina; vuelve a capturar al poner otro producto.
- **Daño sin confundir sombras**: se estima cómo cae la luz sobre la fruta (superficie cúbica ajustada por mínimos cuadrados, ignorando las manchas) y es mancha lo que queda bastante más oscuro que *esa* luz local. Así la sombra del lado no iluminado no cuenta como daño.
- **Zoom al producto**: la vista se acerca a la fruta (con un minimapa de la vista completa) y la foto de la lámina también.
- **Cámara estable**: el zoom sigue una caja *estabilizada* (zona muerta: el temblor de unos píxeles de la silueta se ignora; un cambio grande se sigue con una transición suave de ~0.45 s) y su aumento máximo es ~2x. Las medidas son la mediana de las últimas 7 lecturas con un promedio suave; el estado y el calibre son los más repetidos; el producto reconocido necesita ~6 cuadros parecidos para decidirse o cambiar; y si la detección falla en un cuadro suelto se sostiene la anterior (sin parpadeo).

## Cómo ejecutarlo (VS Code)
1. Abra esta carpeta en VS Code.
2. Pulse **F5** (o el menú *Ejecutar y depurar*) y elija:
   - **1. Cámara en vivo**: inspección real con la cámara web.
   - **2. Simulación de validación**: frutas artificiales de tamaño conocido; compara la integral numérica con las fórmulas exactas (πR², 4/3πab²). El error es menor al 1 %.

Desde la terminal también funciona: `python camara.py` (o `python camara.py 1` si tiene otra cámara).

Instalación para escritorio: `pip install -r requirements-escritorio.txt`

## Versión web (celular o cualquier navegador)
La página usa la cámara **del navegador** (en el celular, la trasera) o una foto subida, y el servidor aplica los mismos cálculos.
- Local: `pip install flask` y luego `python app.py` → abrir http://localhost:8000
- Railway: *New Project → Deploy from GitHub repo* → elegir este repositorio → *Settings → Networking → Generate Domain*. La configuración ya está en `railway.json` (usa `requirements.txt` con OpenCV sin pantalla).
- La cámara del navegador solo funciona con HTTPS (Railway lo da) o en `localhost`.
- La calibración y el historial de capturas se guardan en el navegador de cada dispositivo.
- **Probar sin cámara**: la pantalla inicial muestra las 7 fotos de frutas de la tabla de colores, cada una con su paleta; al tocar una se analiza. Su escala es **supuesta** (se eligió para que cada producto mida su tamaño típico, p. ej. una naranja de 7.8 cm), así que sus medidas son ilustrativas. Enlaces directos para compartir: `/?ejemplo=pera` (claves: `naranja`, `limon`, `manzana-roja`, `manzana-verde`, `mango`, `banano`, `pera`), `/?tabla` (la tabla completa), `/?como` (las fórmulas) y `/?mision` (la misión y la visión).
- Junto a los resultados se ven los **colores medidos** en la piel (los 4 principales, con su %) al lado de la **paleta de la tabla** del producto; la lámina también los muestra.
- En el celular, el producto, su estado y el área y el volumen se muestran **sobre la cámara**, para no tener que bajar mientras se apunta; la barra inferior tiene Cámara, Foto, Capturar, Cambiar y Auto.

## Productos curvos: el eje curvo (banano)
El método de discos clásico gira la silueta alrededor de un eje **recto**. Un banano es curvo, y con eje recto su volumen sale mal (los discos verticales cortan el banano en diagonal y lo "engordan"). Por eso, para productos alargados y curvos:

1. **Eje curvo**: la línea media de la silueta, c(x) = [f(x) + g(x)]/2, suavizada con un polinomio de grado 3 (mínimos cuadrados).
2. **Largo real = longitud de arco**: L = ∫ √(1 + c′(x)²) dx. La cuerda (eje recto) subestima el largo del banano.
3. **Radio perpendicular**: si la tangente forma un ángulo θ con el eje x (tan θ = c′(x)), el grosor vertical f − g mide 2r/cos θ, así que r⊥ = [(f − g)/2]·cos θ.
4. **Volumen**: discos de grosor ds perpendiculares a la curva: V = π ∫ r⊥(s)² ds = π ∫ r⊥(x)² √(1 + c′(x)²) dx.

Si el producto es recto, c′(x) = 0 y todo se reduce al método de discos normal (los resultados de la demo no cambian). La lámina muestra los discos perpendiculares al eje curvo y el sólido 3D como un tubo que sigue la curva.

Validación con bananos sintéticos de volumen y largo exactos:

| Banano sintético | Volumen con eje recto | Volumen con eje curvo | Largo por la cuerda | Largo por el arco (real) |
|---|---|---|---|---|
| Curvo (flecha 0.15) | +6.2 % | +2.9 % | 18.3 cm | 19.2 cm (19.0) |
| Muy curvo (flecha 0.22) | +10.3 % | +3.4 % | 16.6 cm | 18.0 cm (18.0) |

Con el flujo completo (detección + alineación + eje curvo), el error medio de volumen fue −1.8 % (banano maduro) y −0.2 % (banano verde).

## Teorema de Fubini (en la lámina)
Fubini dice que una integral doble se puede calcular como dos integrales seguidas, **en cualquier orden**: ∬_R F dA = ∫ₐᵇ[∫ F dy]dx = ∫_c^d[∫ F dx]dy. La integral de adentro recorre un *corte* de la región (una columna o una fila). La lámina de cada captura tiene una sección que lo comprueba con la fruta medida (`calculo.fubini`):

1. **Área en los dos órdenes**: por columnas, ∫ₐᵇ[∫_{g(x)}^{f(x)} dy]dx = ∫(f − g)dx (lo que mide el programa), y por filas, ∫_c^d[largo del corte horizontal]dy. Dan exactamente lo mismo. Ojo con el **banano**: una fila horizontal lo cruza en **2 tramos**, y la integral de adentro es la suma de los dos, no "derecha − izquierda" (eso daría 69.2 cm² en vez de 51.3 cm² con la foto de ejemplo). Por eso el programa integra por columnas, a lo largo del eje.
2. **Volumen: discos = capas cilíndricas**. En el plano (x, ρ) la región es 0 ≤ ρ ≤ r(x) y cada punto aporta 2πρ (el anillo de radio ρ). Integrando primero ρ salen los discos, ∫[∫₀^{r(x)} 2πρ dρ]dx = π∫r²dx; integrando primero x salen las capas, ∫₀^R 2πρ ℓ(ρ) dρ, con ℓ(ρ) = largo de la parte más gruesa que ρ. Así Fubini **justifica el método de discos**.
3. **Volumen como integral doble sobre la silueta**: sobre cada punto de la foto el sólido tiene un grosor 2√(r² − v²) (v = distancia al eje), así que V = ∬ 2√(r² − v²) dA = ∫[∫_{−r}^{r} 2√(r² − v²) dv]dx = ∫ πr² dx (la integral de adentro es el área del círculo). Se suma con cuadritos de 1 píxel.

Con las 7 fotos de la tabla, los tres volúmenes coinciden con una diferencia de 0.03 % como máximo (por ejemplo, naranja 250.7 cm³ por los tres caminos). En el banano (eje curvo) x pasa a ser s, la posición sobre el arco, y r pasa a ser r⊥.

## La tabla de colores: entrenamiento base
La tabla *Configuración de colores en frutas y verduras* (`web/ejemplos/tabla-colores.jpg`) es la base del reconocimiento: "cada fruta y verdura tiene una combinación única de colores que permite identificarla".
- **Productos y paletas**: las 7 frutas de la tabla (sin tomate ni aguacate) y sus 4 colores (campo `paleta` en `productos.py`, medidos en los círculos de la tabla).
- **Fotos de ejemplo**: las fotos de las 7 frutas se recortaron de la tabla (`web/ejemplos/*.jpg`). `ejemplos.json` guarda la escala supuesta de cada una.
- **Entrenamiento**: `python entrenar_tabla.py` analiza las 7 fotos con el mismo proceso que la cámara y guarda sus rasgos en `entrenamiento_tabla.json`. El reconocimiento los usa como ejemplos de referencia (vecino más cercano, con un umbral estricto porque son fotos de estudio).
- **Perfiles ajustados con la tabla**: las reglas de cada producto se ajustaron para reconocer esas fotos sin empeorar las pruebas anteriores.

Resultados: las 7 fotos de la tabla se reconocen todas, también borrosas, oscuras, con luz cálida o fría, comprimidas, giradas o con ruido, con la cámara calibrada y sin calibrar (112/112). Solo con las reglas (sin los ejemplos de la tabla) también acierta 7/7, calibrada y sin calibrar.

## Cómo reconoce el producto
1. **Corrige el color de la luz** (balance de blancos) si el fondo alrededor del producto es claro y neutro (hoja, pared, mesa gris): así una manzana roja con luz amarilla no parece naranja.
2. **Mide rasgos**: histograma de tonos de la piel, saturación, brillo, palidez (piel casi sin color), zonas casi negras, **alargamiento** (eje mayor/eje menor de la elipse de momentos), **curvatura** del eje (banano), **asimetría** (el cuello de la pera), **extensión** y **solidez** de la silueta (qué tan llena y maciza es) y **grosor en cm**.
3. **Ejemplos enseñados** (si hay): si la fruta se parece lo suficiente a un ejemplo guardado, gana ese producto (vecino más cercano).
4. **Fotos de la tabla**: si se parece mucho a una de las 7 fotos de frutas de la tabla de colores, ese producto.
5. **Reglas** de cada ficha (`productos.py`): puntaje = color × forma × curvatura × viveza × brillo × palidez × tamaño (× asimetría, extensión y solidez si la ficha las usa). Una ficha puede tener **variantes** (p. ej. *Limón*: limón amarillo alargado o lima verde redonda).
6. La sección **"¿Por qué?"** muestra los 3 candidatos (con su paleta) y el método usado, para revisar cualquier confusión.

**Calibrar mejora el reconocimiento**: con la escala real, el tamaño separa productos de color y forma parecidos (una lima mide ~4-5 cm; una manzana, 7-8 cm). El tamaño solo *ayuda*: si la escala no corresponde a la distancia actual (calibró a otra altura o el celular está en la mano), no puede descartar al producto correcto. **Enseñar** (botón *Guardar ejemplo* o tecla `E`) con 2-3 ejemplos por producto adapta el programa a sus frutas y su luz; en la web se guardan en el navegador y en escritorio en `entrenamiento.json`.

Prueba con frutas sintéticas (18 tipos de fruta × 4 escenas de luz/fondo, calibrado y sin calibrar, incluidas la pera y frutas que no se usaron para ajustar): acierta el 100 % (288/288). Con luz cálida sobre madera (el color no se puede corregir) acierta el 87.5 % —confunde la manzana amarilla con la roja y la lima con la manzana verde— y el 100 % tras enseñar ejemplos. La versión de reconocimiento original acertaba el 53 % en las frutas (confundía siempre la manzana verde con limón).

## El estado: red neuronal + daño medido
El daño se mide con cálculo integral: el área dañada es una suma doble de Riemann sobre los píxeles dañados. Al principio solo contaban las **manchas oscuras**, y con fotos reales de fruta podrida eso no basta: el **moho blanco o verde**, la **piel arrugada** o el **café claro o parejo** no son "manchas más oscuras que la luz". Con fotos de prueba de fruta real, una manzana podrida daba en promedio 0.5 % de daño, y decidir solo con el daño mandaba a DESCARTE apenas el **3.5 %** de las frutas podridas (la mayoría salían BUENO o INMADURO). Por eso se hicieron dos cosas: el área dañada también cuenta la **piel con color de podrido**, y una **red neuronal** decide el estado junto con el daño.

**La red neuronal decide junto con el daño.** En **manzana, banano, naranja, limón y mango**, una **red neuronal** que aprendió de fotos reales calcula la probabilidad de que la fruta esté podrida, P(podrido), y el estado se decide con las dos cosas:

| Lo que ve la red | Estado |
|---|---|
| P(podrido) ≥ 50 % (la ve podrida) | **DESCARTE** |
| 40 % ≤ P(podrido) < 50 % (duda) | **REGULAR** (o DESCARTE si el daño medido ya lo exige) |
| P(podrido) < 40 % (la ve fresca) | decide el **daño medido**, como siempre: BUENO, REGULAR o DESCARTE (e INMADURO por el color) |

Los dos umbrales se eligieron con las fotos de **validación** (con las 5 frutas siguen siendo los mejores) y se midieron con las de **prueba**. La página, la lámina y el CSV muestran también el estado que daría *solo el daño* y el motivo de la decisión. Con la pera, que la red no conoce, decide solo el daño medido.

**El área dañada: manchas oscuras + color de podrido.** Para manzana, banano, naranja y limón se aprendió de fotos qué colores aparecen mucho más en la piel podrida que en la sana (`entrenar_colores_dano.py` → `colores_dano.json`): para cada color de la piel (espacio Lab, 8 × 32 × 32 casillas) se calcula la razón r = ln( P(color | fruta podrida) / P(color | fruta fresca) ). Un píxel es "color de podrido" si r > 1.2, y que cuente depende de lo que vio la red (**teorema de Bayes**: lo que ya se sabe de la fruta cambia cuánto pesa el color):
- si la red la ve **podrida o duda**, esos colores se suman a las manchas oscuras;
- si la ve **fresca**, el color **no cuenta** (solo las manchas oscuras): en fotos de celular, la sombra de la parte de abajo, los brillos o la mano se parecen a los colores de podrido aprendidos con fotos de estudio. Con las fotos de prueba, las frutas frescas mandadas por error a DESCARTE bajaron del 11.7 % al 4.1 %, y las podridas siguen detectadas (98.1 % → 97.4 %).

La página muestra el daño separado en "color de podrido" y "manchas oscuras". En fotos de prueba de Kaggle, el daño típico de una fruta podrida pasó de 0.5 % a 33 % (manzana), de 5.8 % a 59 % (banano) y de 0 % a 15 % (naranja). Dos ajustes salieron de mirar los datos:
- **Limón**: en su dataset los limones malos además son más maduros (amarillo más intenso), y la tabla marcaba como "podrido" el amarillo vivo de un limón sano. Por eso en el limón solo cuentan los colores **más apagados que la piel sana** (una mancha de podrido o moho es café o gris): un limón malo da en mediana 4.4 % de piel con color de podrido y uno bueno 0.3 %.
- **Mango**: no tiene tabla de colores. En su dataset los mangos sanos son de otra variedad y madurez (verdes o rojos) que los enfermos (amarillos maduros), así que el color separaba la variedad, no lo podrido: un mango maduro sano habría salido con más de la mitad "podrida". En el mango el área dañada son solo las manchas oscuras (sus enfermedades son manchas oscuras), y el estado lo decide sobre todo la red.

**Resultados.** Fotos de prueba que la red nunca vio: 1 824 fotos (206 de Kaggle, 1 184 de FruitNet, 310 limones y 124 mangos), 2 257 casos: los limones y mangos, fotografiados de cerca, se pegaron con su silueta sobre una mesa gris y una de madera, con margen, para que el detector de la página los encuentre como con la cámara. Cada caso pasa por la página completa (detección, daño, red y decisión). *Antes* es la versión anterior (red de manzana, banano y naranja con fotos de Kaggle; limón y mango solo con el daño):

| Fruta (casos) | Acierto antes | **Acierto ahora** | Podridas → DESCARTE (antes → ahora) | Frescas → DESCARTE, error (antes → ahora) |
|---|---|---|---|---|
| Manzana (385) | 80.0 % | **96.1 %** | 92.1 % → 97.4 % | 31.8 % → 5.1 % |
| Banano (309) | 79.0 % | **96.1 %** | 96.6 % → 99.3 % | 36.6 % → 6.7 % |
| Naranja (403) | 78.9 % | **93.3 %** | 93.1 % → 94.1 % | 35.7 % → 7.5 % |
| Limón (913) | 54.1 % | **98.1 %** | 3.9 % → 98.2 % | 0 % → 1.9 % |
| Mango (247) | 25.1 % | **98.4 %** | 1.1 % → 97.9 % | 0 % → 0 % |
| **Todas (2 257)** | 63.2 % | **96.7 %** | 45.1 % → 97.4 % | 17.6 % → 4.1 % |

(Acierto = descartar las podridas y no descartar las frescas.) Con las fotos de estudio de Kaggle el acierto se mantiene (99.0 % → 98.5 %); la mejora en manzana, banano y naranja está en las fotos de celular de FruitNet (en la mano, sobre el piso, con sombras), donde la red anterior se equivocaba mucho: sola, acertaba fresco/podrido el 77.5 % de las manzanas, el 77.1 % de los bananos y el 87.4 % de las naranjas; la nueva, el 96.7 %, el 95.6 % y el 94.1 %. Las 7 fotos de la tabla de colores (frescas) siguen en BUENO.

**La red**
- **Datos** (4 datasets; las fotos no se suben al repositorio, solo el modelo entrenado):

  | Dataset | Frutas | Fotos | Cómo son |
  |---|---|---|---|
  | *Fruits fresh and rotten for classification* (Kaggle `sriramr/fruits-fresh-and-rotten-for-classification`; licencia desconocida) | manzana, banano, naranja | 1 511 distintas | de estudio o internet |
  | *FruitNet: Indian fruits dataset with quality* (Meshram y Patil, 2022; Kaggle `shashwatwork/fruitnet-indian-fruits-dataset-with-quality`; CC BY-SA 4.0) | manzana, banano, naranja, lima (limón verde) | 9 044 | con celular, en la mano o sobre el piso |
  | *Lemon Quality Dataset* (Kaggle `yusufemir/lemon-quality-dataset`; CC0) | limón amarillo | 2 076 (y 452 del fondo vacío) | sobre cemento |
  | *MangoFruitDDS* (Faye, Diop, Mbaye, Diedhiou y Dione, 2023, Mendeley Data, doi:10.17632/jvszp9cbpw.3; Kaggle `warcoder/mangofruitdds`) | mango sano y con alternaria, antracnosis, moho negro o pudrición del pedúnculo | 838 | con el fondo quitado |
- **Red**: MobileNetV2 preentrenada con ImageNet, con la última capa cambiada a **10 salidas** (fresca o podrida de cada una de las 5 frutas; transferencia de aprendizaje), entrenada 12 épocas. P(podrido) = suma de las probabilidades (softmax) de las 5 clases podridas. Acierta fresco/podrido el **100 %** de las fotos de prueba de Kaggle (la anterior, 99.1 %), el 97.9 % de las de FruitNet, el 99.4 % de los limones y el 100 % de los mangos, y reconoce la fruta el 99.5 % de las veces. Hay pocos mangos sanos (144 para entrenar): al entrenar, cada clase sale con probabilidad proporcional a la raíz de su número de fotos.
- **En la página**: el modelo (`modelo_frescura.onnx`, 9 MB) lo ejecuta OpenCV, sin PyTorch en el servidor, y tarda unos 5-15 ms por cuadro. Recibe un cuadrado alrededor del producto detectado. Solo se usa con las frutas que conoce (manzana roja o verde, banano, naranja, limón y mango).
- **Trampa 1: fotos repetidas.** En el dataset de Kaggle, de sus 13 599 imágenes solo 1 511 son fotos distintas; las demás son copias giradas, espejadas, desplazadas o con ruido, repartidas al azar entre `train` y `test`. En FruitNet hay ráfagas (fotos seguidas de la misma fruta) y en los otros, la misma fruta fotografiada otra vez. Medir con fotos ya vistas no vale: las copias van con su original, y las fotos casi iguales (según una red de ImageNet, o tomadas con segundos de diferencia) se juntan en grupos; cada grupo va entero a 70 % entrenamiento, 15 % validación o 15 % prueba (`datos_frutas.py`). La división de Kaggle es la misma de antes, para poder comparar.
- **Trampa 2: el fondo.** En Kaggle las frutas frescas casi siempre están sobre fondo blanco y las podridas muchas veces sobre madera o tela; en MangoFruitDDS los mangos sanos son fotos de catálogo sobre blanco y los enfermos están sobre cajas. Una red entrenada así aprende "fondo de color = podrido". Por eso, al entrenar, la fruta se recorta con su silueta (el detector de la página; en los limones sobre cemento, GrabCut; en los mangos, la versión sin fondo) y se pega sobre fondos al azar (colores, degradados, rayas tipo madera o tela, texturas de fotos reales como el cemento o los pisos de FruitNet, a veces con sombra).

Para volver a entrenar (unos 20 minutos con una tarjeta NVIDIA RTX 2080 Ti):
```
pip install -r requirements-entrenamiento.txt
python entrenar_frescura.py "C:\ruta\del\dataset\dataset" --otros "C:\ruta\de\los\otros"
python entrenar_colores_dano.py "C:\ruta\del\dataset\dataset" --otros "C:\ruta\de\los\otros"
```
La primera ruta es la carpeta del dataset de Kaggle que tiene `train` y `test`; `--otros` es una carpeta donde estén descomprimidos FruitNet, Lemon Quality Dataset y MangoFruitDDS (se buscan solos). Sin `--otros` la red aprende solo manzana, banano y naranja. Si el entrenamiento se corta al final, `--solo-evaluar` termina con el mejor punto guardado. `modelo_frescura.json` y `colores_dano.json` guardan los resultados de la prueba. `entrenar_colores_dano.py` no necesita PyTorch.

## Fruta partida: ¿qué fruta es? ¿está mala por dentro?
Si la fruta se parte a la mitad, la cámara ya no ve la piel sino la **cara del corte**: la carne, el corazón o las semillas y un borde delgado de piel. Todo sigue **igual que con la fruta entera**: el producto es el mismo de la lista (Naranja, Limón, Manzana roja, Manzana verde, Mango, Banano, Pera o Genérico), marcado como *partida*, con los mismos estados BUENO / REGULAR / DESCARTE y la misma forma de decidir (una red neuronal junto con el daño medido). Solo cambia lo que se mira (`corte.py`):

1. **Una segunda red neuronal** (MobileNetV2, como la de fresco/podrido) entrenada con fotos reales de frutas partidas. Dice si la fruta está **partida**, **qué fruta es** y si está **mala por dentro**. Sus 9 clases: no partida, manzana, pera, naranja, limón, mango, banano, otra fruta partida y *mala* (cualquier fruta partida mala por dentro).
2. **La forma del corte, con cálculo integral**, para la pareja más difícil: manzana o pera. El **centroide** de la sección (el primer momento del área entre curvas dividido por el área):

   x̄ = ∫ₐᵇ x·[f(x) − g(x)] dx / ∫ₐᵇ [f(x) − g(x)] dx

   medido desde el extremo más angosto, como fracción del largo L. Una manzana partida a lo largo es casi simétrica: x̄/L ≈ 0.50. La pera tiene **cuello** y su carne se concentra en la base ancha: x̄/L ≈ 0.55-0.62. También se mide el **cuello** (el ancho a 20 % del largo desde el extremo angosto, entre el ancho máximo): pera ≈ 0.4-0.6, manzana ≈ 0.75-0.9. El centroide y el cuello se suman a lo que ve la red (en log-momios). La manzana se decide **roja o verde** por el color de la piel del borde del corte.

**El estado** (la misma regla de la red fresco/podrido):

| Lo que ve la red | Estado |
|---|---|
| P(mala por dentro) ≥ 50 % | **DESCARTE** |
| 40 % ≤ P(mala) < 50 % | **REGULAR** (o DESCARTE si el daño medido ya lo exige) |
| P(mala) < 40 % (la ve sana) | manzana y pera: decide el **daño medido por dentro** (≥ 8 % del corte REGULAR, ≥ 20 % DESCARTE); las demás frutas: BUENO |

**El daño por dentro** es la carne café u oscura (podredumbre, golpes, el túnel de un gusano, el corazón podrido), comparada con la carne sana de esa misma fruta y con la luz que le llega. Su área es una suma doble de Riemann, A_daño ≈ Σ ΔA, como porcentaje del área del corte. No cuentan el borde de piel, las semillas ni las estructuras delgadas del corazón y del tallo. Solo decide en manzana y pera, cuya carne es crema y pareja: en cítricos, mango y otras, los gajos, las fibras y el color de la carne lo engañan (con las fotos de prueba, un tercio de esas frutas sanas pasaba de 15 %), así que ahí decide la red.

**Las medidas de la mitad**: el área es la de la cara del corte (una sección transversal) y el volumen es el de la **mitad** del sólido de revolución, V = ½·π∫ₐᵇ r(x)² dx (en el banano, sobre el eje curvo). La lámina dibuja media vuelta del sólido y muestra el centroide y lo que ve la red por dentro. Sobre un fondo claro la carne blanca se confunde con el fondo y solo se ve el borde de piel (a veces punteado) y el corazón: la detección engruesa ese borde, rellena el anillo y lo vuelve a adelgazar, y así sale la cara completa (si no, tomaba solo el corazón).

En la página, **Vista** permite forzar *Fruta entera* o *Fruta partida* (por defecto, automática); en la aplicación de escritorio, la tecla `V`.

**Los datos.** No hay un dataset libre de manzanas y peras partidas, así que se armó uno (`datos_corte.py`): unas 5 900 fotos de licencia libre de **Wikimedia Commons** (National Fruit Collection del Reino Unido, fotos de variedades de Joergens.mi, categorías de frutas partidas) y de **Openverse** (Creative Commons, sobre todo Flickr; sin licencias "sin obras derivadas"). Cada fruta de cada foto se recortó (por color del fondo y con el detector de objetos OWLv2), CLIP sugirió una etiqueta y **todas las frutas partidas se revisaron a ojo** (unos 1 500 recortes; se descartaron rodajas, trozos, platos y dibujos). La fruta mala por dentro real viene de **rodajas de 11 manzanas con pardeamiento interno** (Schut, Trull y Couvée, 2023, Zenodo doi:10.5281/zenodo.8167285, CC BY 4.0) y de unas pocas fotos de internet; al entrenar, además, a las frutas partidas sanas se les **pinta una podredumbre sintética** (manchas cafés irregulares, el corazón podrido, el túnel de un gusano, un golpe) y pasan a ser "mala". Como fruta entera se usaron también FruitNet, el dataset de limones y el de mangos. Las fotos no se suben al repositorio: `corte_etiquetas.json` guarda la etiqueta de cada recorte y `corte_fuentes.json` el autor y la licencia de cada foto.

**Resultados** (fotos que la red nunca vio; división por variedad o por autor): ¿partida o entera? acierta el 98 % (solo el 1.1 % de las frutas enteras se ve como partida); la fruta, el 84-92 % solo con la red. Con la forma del corte, **las 9 peras partidas de prueba y validación salen Pera** (la red sola acertaba la mitad) y las manzanas, el 95-100 %. Pegadas sobre una mesa gris y analizadas como con la cámara, de 62 frutas partidas sanas de fotos reales 59 salen BUENO, 3 REGULAR y ninguna DESCARTE; las 12 manzanas con pardeamiento interno salen DESCARTE. Las 7 fotos de la tabla (enteras) siguen igual. Son pocas fotos de prueba por fruta: los porcentajes son orientativos.

Para volver a entrenar (las fotos se descargan con pausas para no sobrecargar Wikimedia):
```
python datos_corte.py recolectar      # lista de fotos (Commons y Openverse)
python datos_corte.py descargar
python datos_corte.py recortar        # y "detectar" (OWLv2) y "pre_etiquetar" (CLIP), opcionales
python datos_corte.py etiquetas       # corte_etiquetas.json y corte_fuentes.json (con la revisión a ojo)
python entrenar_corte.py              # modelo_corte.onnx + modelo_corte.json (unos 5 minutos con la RTX 2080 Ti)
```

## Recomendaciones para la cámara real
- Un fondo de color **distinto** al producto (mesa, mantel u hoja) y buena luz. Que el producto no toque el borde de la imagen.
- Calibre la escala una vez: ponga **sola** una tarjeta de color (carnet o tarjeta de crédito, 8.56 cm) frente a la cámara, a la misma distancia que las frutas, y pulse **K**. Se guarda en `calibracion.json`. Si cambia la altura de la cámara, vuelva a calibrar.
- Para frutas de color parecido al fondo (por ejemplo, una manzana verde sobre un mantel verde), pulse **B** con la escena vacía y luego ponga el producto, o use un fondo de otro color.
- El banano debe caber completo en la imagen, sin tocar el borde.
- Si la detección falla, pulse **M** para ver la máscara y mueva la barra *Sensibilidad* (más alta = detecta productos más pálidos; más baja = ignora más sombras).

## Teclas
`0` reconocer automáticamente · `1-9` elegir producto (los primeros 9) · `N`/`P` producto siguiente/anterior · `E` enseñar ejemplo · `A` captura automática · `Z` zoom · `C`/`Espacio` capturar a mano · `K` calibrar · `B` fondo · `D` discos · `M` máscara · `V` vista (automática / entera / partida) · `Q`/`Esc` salir

Cada captura guarda en `capturas/`: la foto, una **lámina con las gráficas de cálculo** (área entre curvas, discos, sólido 3D, convergencia de Riemann y teorema de Fubini) y una fila en `resultados.csv` (se abre con Excel).

## Agregar otros productos
Edite `productos.py` y agregue una ficha antes de *Genérico* (color de madurez, umbrales, calibre por diámetro o por largo, eje curvo si lo necesita, su paleta, y el perfil de reconocimiento: colores típicos, alargamiento, curvatura, saturación, brillo, palidez y diámetro). El cálculo de áreas y volúmenes es el mismo para cualquier producto. Si agrega su foto a `web/ejemplos/` y a `ejemplos.json`, corra `python entrenar_tabla.py` para que también sea un ejemplo de referencia.

## Limitaciones (para mencionar en el informe)
- El método de discos supone secciones **circulares** alrededor del eje (recto o curvo). Funciona bien con las frutas redondas y con el banano (eje curvo). Productos que no son sólidos de revolución (una hoja, un brócoli) o que son huecos (un pimiento) no están incluidos: se medirían como *Genérico*.
- La **red neuronal** decide en manzana, banano, naranja, limón y mango, y actúa cuando el producto se reconoce o se elige a mano. Una fruta muy podrida pierde su color, y el reconocimiento por color puede confundirla con otro producto: en ese caso, elija el producto a mano. Con la pera decide solo el daño medido, que no ve el moho ni la piel arrugada (no se encontró un dataset con suficientes peras podridas). Las fotos de los datasets no son de su cámara: con la cámara real puede acertar menos (pruébela con frutas frescas y podridas de verdad). Los resultados de limón y mango se midieron con la fruta pegada sobre mesas de prueba, y hay pocos mangos sanos (30 fotos de prueba). Aunque las fotos casi iguales se agrupan, la misma fruta vista por otro lado puede quedar en entrenamiento y en prueba: los porcentajes pueden ser algo optimistas.
- El **color de podrido** se aprendió para manzana, banano, naranja y limón (no para el mango, ver arriba). El moho blanco o verde de las naranjas se detecta solo en parte: se parece a los brillos de la luz y a las hojas verdes que aparecen en las fotos de frutas frescas. El área dañada usa la pista de la red (el color solo cuenta si la ve podrida o duda), así que no es una medida independiente de ella; en el mango, y en una fruta que la red ve fresca, el área dañada son solo las manchas oscuras.
- La cámara ve una proyección 2D. La silueta está un poco más cerca de la cámara que la hoja, así que la escala tiene un pequeño error de perspectiva.
- El reconocimiento usa reglas de color, forma y tamaño más ejemplos (los de la tabla y los que usted enseñe, por vecino más cercano), no una red neuronal (la red neuronal decide fresco / podrido, no qué fruta es). Los pares más difíciles son **lima / manzana verde** (sin calibrar; el tamaño los separa) y, con luz cálida, **manzana amarilla / manzana roja**: calibre, enseñe 2-3 ejemplos de cada uno o elija el producto a mano. Las fotos de la tabla son de estudio: con la cámara real decide sobre todo el perfil de cada producto. Las pruebas son con frutas sintéticas: con frutas reales los porcentajes pueden ser menores.
- Las pecas de un banano maduro son normales: en el banano solo cuentan como daño las manchas muy oscuras. En las zonas con poca luz el umbral de daño baja con la luz y se ignoran las grietas finas, así que solo cuentan las manchas grandes.

- **Fruta partida**: hay pocas fotos libres de fruta partida mala por dentro (casi todas de manzana) y de mango y banano partidos (3 de cada uno): para la fruta mala, la red se apoya en las rodajas de Zenodo, en la podredumbre pintada al entrenar y, en manzana y pera, en el daño medido; para el mango y el banano partidos ayuda el reconocimiento por color y forma. Una **pera partida por el ecuador** es redonda como una manzana: la forma no ayuda y la red suele decir manzana. Una manzana o pera recién partida se oxida al aire (café claro y parejo): eso no es podredumbre, pero si pasa mucho tiempo puede contar como daño. Conviene probarla con la fruta real antes de presentarla; si se confunde, elija *Vista: fruta partida* y el producto a mano.

## Archivos
- `calculo.py`: las integrales (área, volumen, sumas de Riemann y la comprobación con el teorema de Fubini)
- `vision.py`: detección automática, reconocimiento, alineación del eje, manchas, madurez y clasificación
- `camara.py`: aplicación en vivo
- `reporte.py`: lámina de gráficas
- `demo_sintetica.py`: simulación de validación
- `productos.py`: fichas de producto (con la paleta de la tabla de colores)
- `entrenar_tabla.py` → `entrenamiento_tabla.json`: entrenamiento base con las fotos de la tabla
- `frescura.py`: red neuronal fresco / podrido (ejecuta `modelo_frescura.onnx` con OpenCV) y la decisión del estado junto con el daño
- `entrenar_colores_dano.py` → `colores_dano.json`: los colores de piel podrida (manzana, banano, naranja y limón) que suma el área dañada
- `datos_frutas.py`: los 4 datasets para los dos entrenamientos (división sin fotos repetidas entre entrenamiento y prueba, y siluetas)
- `entrenar_frescura.py` → `modelo_frescura.onnx` + `modelo_frescura.json`: entrenamiento de la red con los 4 datasets (necesita `requirements-entrenamiento.txt`)
- `corte.py`: fruta partida: la red (ejecuta `modelo_corte.onnx` con OpenCV), el centroide del corte, el daño por dentro y la decisión del estado
- `datos_corte.py` → `corte_etiquetas.json` + `corte_fuentes.json`: las fotos de fruta partida (Commons y Openverse), sus recortes y sus etiquetas (revisadas a ojo), con el autor y la licencia de cada foto
- `entrenar_corte.py` → `modelo_corte.onnx` + `modelo_corte.json`: entrenamiento de la red de la fruta partida (podredumbre sintética, rodajas con pardeamiento interno de Zenodo)
- `web/ejemplos/`: la tabla de colores, las fotos recortadas de las 7 frutas y `ejemplos.json`
