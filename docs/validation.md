# Validación: puntos de referencia etiquetados a mano

La etapa 5 compara nuestro cambio con el de GMW, pero GMW es otro mapa con sus propios errores: donde los dos no
coinciden (los cayos y Jardines del Rey entre 2019-20 y 2024-25, `docs/evolution.md`) no dice cuál acierta. La
referencia tiene que salir de personas mirando las imágenes. Con una muestra aleatoria estratificada de puntos,
etiquetados a ciegas, se estiman sin sesgo el área de cambio, su intervalo y la exactitud de nuestro mapa y del de GMW
(Olofsson et al. 2014, *Good practices for estimating area and assessing accuracy of land change*).

## 1. La muestra (`scripts/validation_sample.py`)

400 puntos: 200 por región, repartidos en 6 estratos según nuestros mapas filtrados de 2019-20 y 2024-25 (el periodo
limpio) y GMW 2020 → 2025:

| Estrato | Puntos por región | Por qué |
|---|---:|---|
| `gain`: ganancia en nuestro mapa | 40 | estimar cuánta de nuestra ganancia es real |
| `loss`: pérdida en nuestro mapa | 40 | lo mismo para la pérdida |
| `gmw_change`: GMW cambia, nosotros no | 40 | donde los dos discrepan: decide quién acierta |
| `stable_mangrove`: manglar estable | 40 | exactitud del manglar |
| `near_no_mangrove`: no manglar a menos de 300 m de manglar | 30 | ahí se esconden las ganancias que se nos escapan |
| `far_no_mangrove`: el resto | 10 | comprobar que lejos del manglar no hay manglar |

Dentro de cada estrato todos los píxeles comparables tienen la misma probabilidad de salir (sin reemplazo, semilla
fija: correr el script otra vez da los mismos puntos). Los estratos pequeños llevan muchos más puntos de los que les
tocarían por área; el estimador lo corrige con el peso de cada estrato (`stratum_pixels`). Cada punto se etiqueta en
las **tres** temporadas, así que también se comprueba 2017-18.

Escribe:

- `annotations/validation/points.csv`: lo que ve quien etiqueta, solo `id`, `lon`, `lat`, en orden aleatorio.
- `annotations/validation/design.csv`: lo que **no** debe mirar quien etiqueta: estrato, sus píxeles, bloque, fila,
  columna, nuestro mapa y GMW en cada punto.
- `data/processed/validation_chips/` (fuera de git): para cada punto y temporada, el compuesto en color verdadero y
  en falso color (infrarrojo, rojo, verde), de cerca (480 m) y de entorno (1,6 km), con el mismo contraste en las tres
  temporadas.

Hace falta haber corrido antes la etapa 5 (`scripts/evolution_maps.py`, que escribe `data/processed/change/unet/`).

    python scripts/validation_sample.py   # medio minuto

## 2. Etiquetar (`scripts/validation_app.py`)

    python scripts/validation_app.py      # abre http://127.0.0.1:8765

Es una página local (solo en tu computadora, sin instalar nada más) que enseña las tres temporadas de cada punto.
Para cada una se elige **Manglar**, **No manglar** o **No se ve** para el píxel del centro (10 m), con confianza alta o
baja y una nota opcional. Nunca muestra nuestro mapa, el de GMW ni el estrato, para que la etiqueta no se contagie de
ninguno. La guía de qué es manglar en la imagen y los atajos de teclado están al pie de la página; con los atajos un
punto lleva unos 15–30 segundos, unas 2–3 horas los 400.

Las etiquetas de cada persona se guardan en `annotations/validation/labels/<nombre>.csv` en cada punto (se puede
cerrar y seguir otro día). Esos archivos sí van a git: son el dato de referencia del proyecto.

**Para compañeros sin los datos:** basta con el repositorio y la carpeta de chips. Comprime
`data/processed/validation_chips/` (unos 110 MB), compártela, y quien la reciba la descomprime en el mismo sitio de su
copia del repositorio y corre `python scripts/validation_app.py`.

**Doble etiqueta:** lo ideal es que dos personas etiqueten, cada una por su cuenta, los mismos puntos (o al menos un
tercio de ellos). Su acuerdo mide cuán fiable es la referencia; los desacuerdos se revisan juntos al final.

## 3. Lo que sigue

Con las etiquetas: el estimador estratificado del área de ganancia, pérdida y cambio neto por región con su
intervalo, y la exactitud de usuario y productor de nuestro mapa y del de GMW, sobre la misma muestra.
