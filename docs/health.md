# Salud del manglar por zonas

Etapa 6 del proyecto: describir el estado del dosel del manglar (vigor, humedad y clorofila) por zona en 2017-18, 2019-20
y 2024-25, y cómo cambió. Es una salud relativa, vista desde el satélite, no una salud ecológica, que requiere datos de
campo. Este documento recoge el método, los resultados y su comprobación; el resumen para el informe está en
`docs/informe-salud.md`.

## Entradas (fuera de git)

- `data/processed/composites/<temporada>/<bloque>.tif`: los compuestos de las tres temporadas (`docs/composites.md`).
- `data/processed/change/unet/<bloque>.tif`: el manglar filtrado de la etapa 5 (`scripts/evolution_maps.py`,
  `docs/evolution.md`).

## Cómo ejecutarlo

Desde la raíz del repositorio:

```
python scripts/health_model.py    # valores de referencia y clases; --classes N fija su número a mano
python scripts/health_maps.py     # mapas y tabla por zona
python scripts/health_figures.py  # figuras de los mapas y de las zonas
python -m unittest discover tests
```

Lo que escribe cada uno está en su docstring. Los mapas quedan en `data/processed/health/` (fuera de git); las tablas, en
`reports/tables/health_*.csv`, y las figuras, en `reports/figures/health_*.png`.

## Método

1. **Píxeles.** El manglar de la etapa 5 en cada temporada, sin los píxeles con aspecto de bruma o nube (azul mayor de
   0,08).
2. **Igualación de las imágenes.** Cada banda de una temporada se multiplica por una ganancia, por región, para que se
   parezca a la de 2019-20. La ganancia se mide en la vegetación de fuera del manglar (etiqueta 0, NDVI mayor de 0,6 en
   2019-20, sin bruma).
3. **Anomalía.** Vigor (NDVI) y humedad (NDMI) de cada píxel frente al dosel típico de su región en 2019-20.
4. **Cambio.** Cada píxel frente a sí mismo en la temporada anterior. Un manglar enano es bajo en todas las temporadas, así
   que aquí no se confunde con un daño, como sí podría ocurrir en la anomalía.
5. **Clases.** Componentes principales de siete índices (NDVI, EVI, NDMI, NBR, GCI, SIPI y ARVI) y una mezcla de
   gaussianas, con una sola clasificación para todas las temporadas.
6. **Píxeles oscuros.** Los de las clases 4 y 5 con infrarrojo cercano corregido menor de 0,16 pasan a la clase 3 (`undark`
   en `src/mangrove/health.py`): sobre suelo oscuro y mojado el rojo es tan bajo que unos arbustos dispersos dan índices
   de dosel cerrado.
7. **MHI.** El Mangrove Health Index, ajustado en Indonesia, solo para comparar con la literatura.

**Número de clases.** Se eligen cinco: el menor número que alcanza el 95 % de la caída del BIC con un acuerdo entre
sorteos de al menos 0,8 (`reports/tables/health_choice.csv`). Con seis el BIC baja algo más, pero el acuerdo cae de 0,88 a
0,55.

**Datos sintéticos.** El método se ensayó con seis bloques simulados de tres doseles conocidos, con luz distinta en cada
temporada, bruma en 2017-18 y un daño añadido en un tercio del manglar de una zona. De esos ensayos salieron dos decisiones:
corregir las bandas y no los índices, y no elegir el número de clases por el mínimo del BIC, que dividía un dosel en dos.
`tests/test_health.py` conserva las comprobaciones principales. Los doseles reales no están tan separados como los
simulados.

## Resultados

Clases, de la menos verde y húmeda (1) a la más (5), y cambio medio de cada píxel desde la temporada anterior, en desviaciones
del cambio propio de la región, con su intervalo del 95 %:

| Región | Temporada | Manglar | Clase 1 | 2 | 3 | 4 | 5 | Cambio |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Zapata | 2017-18 | 46.357 ha | 2 % | 3 % | 16 % | 29 % | 51 % | |
| Zapata | 2019-20 | 47.109 ha | 2 % | 3 % | 16 % | 29 % | 51 % | +0,38 (+0,10 a +0,65) |
| Zapata | 2024-25 | 47.469 ha | 2 % | 3 % | 16 % | 31 % | 48 % | −0,41 (−0,72 a −0,15) |
| Norte | 2017-18 | 29.917 ha | 2 % | 14 % | 41 % | 37 % | 8 % | |
| Norte | 2019-20 | 31.382 ha | 2 % | 10 % | 33 % | 31 % | 24 % | +0,86 (+0,67 a +1,11) |
| Norte | 2024-25 | 31.819 ha | 2 % | 11 % | 26 % | 24 % | 37 % | +0,57 (+0,34 a +0,80) |

Clases unidas en los tres grupos que se distinguen en fotos de alta resolución (`GROUPS` en `src/mangrove/health.py`), con
el intervalo del 95 % de la parte tupida:

| Región | Temporada | Tupido (4 y 5) | Ralo o dañado (2 y 3) | Agua o manglar muerto inundado (1) |
|---|---|---:|---:|---:|
| Zapata | 2017-18 | 80 % (75 a 85) | 18 % | 2 % |
| Zapata | 2019-20 | 80 % (74 a 85) | 18 % | 2 % |
| Zapata | 2024-25 | 79 % (74 a 85) | 19 % | 2 % |
| Norte | 2017-18 | 44 % (28 a 56) | 54 % | 2 % |
| Norte | 2019-20 | 55 % (40 a 67) | 42 % | 2 % |
| Norte | 2024-25 | 60 % (43 a 74) | 37 % | 2 % |

- **Después de 2019-20, la parte tupida del norte solo crece en el Gran Humedal** (62, 78 y 87 %). Los cayos de Santa María y
  Caguanes también se ven más verdes (+0,58, de +0,26 a +0,94), pero no más tupidos.
- **Santa María y Caguanes (20, 27 y 25 %) y Jardines del Rey (8, 22 y 23 % en sus bloques de prueba) siguen mayormente ralos
  o dañados.**
- Los intervalos salen de remuestrear los bloques. No incluyen la incertidumbre de la igualación de las imágenes, que en
  Zapata es la mayor.

Figuras: `health_map_zapata.png` y `health_map_norte.png` (los grupos en las tres temporadas), `health_by_zone.png` (parte
tupida por zona) y `health_check.png` (lo observado en las fotos de cada clase).

### El cambio del norte: ¿manglar o imágenes?

Infrarrojo cercano en los píxeles más limpios (azul menor de 0,035 en todas las temporadas, 3 o más fechas limpias y NDVI
mayor de 0,6 en 2019-20), en 2017-18 / 2019-20 / 2024-25:

| Zona | Manglar | Otra vegetación |
|---|---|---|
| Norte: cayos de Santa María y Caguanes | 0,17 / 0,23 / 0,28 | 0,32 / 0,34 / 0,35 |
| Norte: Gran Humedal del Norte | 0,20 / 0,27 / 0,28 | 0,29 / 0,30 / 0,32 |
| Norte: Jardines del Rey | 0,19 / 0,23 / 0,28 | muy pocos píxeles |
| Zapata: ensenada de la Broa | 0,28 / 0,28 / 0,30 | 0,25 / 0,23 / 0,26 |

La bruma aclara el azul, pero no explica un infrarrojo bajo solo en el manglar. Por eso la ganancia se mide en la otra
vegetación: medida sobre el propio manglar, borra los cambios que afectan a todo él. Cambio medio de la anomalía entre 2017-18
y 2024-25, en desviaciones del dosel de 2019-20, con cuatro correcciones:

| Región | Otra vegetación (elegida) | Sin corrección | Otra vegetación, píxeles más limpios | Sobre el manglar (descartada) |
|---|---|---|---|---|
| Zapata | −0,04 (−0,13 a +0,05) | +0,44 (+0,35 a +0,52) | −0,07 (−0,16 a +0,01) | +0,04 |
| Norte | **+0,88 (+0,68 a +1,13)** | +1,20 (+1,00 a +1,43) | +0,72 (+0,58 a +0,91) | −0,07 |

- **El manglar del norte se ve más verde y húmedo en 2019-20 que en 2017-18 en sus tres zonas** (+0,54 a +0,74), con todas
  las correcciones que no se miden sobre el propio manglar.
- De 2019-20 a 2024-25 el norte sigue subiendo (+0,26), con menos seguridad: +0,14 en los píxeles más limpios, y Jardines del
  Rey no sube (−0,03, de −0,24 a +0,09).
- **En Zapata no hay un cambio distinguible de cero.** Sus variaciones (+0,16 y −0,20) pasan a +0,33 y +0,11 sin la
  corrección, así que no deben leerse como cambios.
- **Es compatible con una recuperación tras el huracán Irma, pero no la demuestra**, porque no hay una temporada anterior al
  huracán. Turner et al. [1] encontraron daños en la mayor parte de los manglares y humedales de la costa norte, con
  descensos que duraron hasta 17 meses: 2017-18 puede no ser el peor momento. También observaron que los bosques secos
  reverdecieron pronto; si la vegetación de control lo hizo, el cambio del manglar sería mayor que el medido.
- **Relación con la etapa 5.** `docs/evolution.md` muestra que la bruma de 2017-18 produce ganancias falsas de superficie en
  el norte. Aquí se comparan solo píxeles que son manglar y están sin bruma en las dos temporadas. En ambas etapas, el
  periodo más fiable para el norte es de 2019-20 a 2024-25.

### Las clases

- Forman manchas: el píxel vecino es de la misma clase entre el 71 y el 89 % de las veces en cuatro de ellas y el 58 % en la
  clase 1.
- La clase 1 (2 %) es agua en el borde del manglar y, en Jardines del Rey en 2024-25, también lo que parece manglar muerto
  inundado. Su NDVI mediano es 0,12, y solo una quinta parte es manglar a la vez para GMW y WorldCover.
- La clase 2 (6 %) no equivale a manglar muerto: la mitad es manglar para ambos mapas y la mitad toca agua abierta.
- En Zapata, entre el 71 y el 77 % de los píxeles conserva su clase de una temporada a la siguiente, y el 98-99 % se mueve una
  como máximo. En el norte la conserva entre el 50 y el 62 %.

## Comprobación con fotos de alta resolución

### Diseño

Se sortearon 30 puntos de cada clase, 150 en total: 106 de 2019-20 y 44 de 2024-25. Se excluyó 2017-18 por su bruma. Cada punto
se observó en una foto de alrededor de 1 m (Esri World Imagery Wayback), tomada a menos de un año del centro de su temporada. Se
anotó, sin ver la clase, cuánto de un cuadro de 30 m estaba cubierto de árboles. Lo esperado se fijó antes de responder:
casi sin árboles en la clase 1; casi sin árboles o con huecos en la 2; con huecos en la 3; casi todo árboles en la 4 y la 5.

**La comprobación es provisional.** Es un etiquetado automático preliminar, revisado solo en parte a mano; falta el
etiquetado independiente por varias personas. Las fotos de los puntos están en el anexo de
`docs/informe-salud.pdf`.

### Resultado

| Clase | Casi todo árboles | Con huecos | Casi sin árboles | Árboles secos | No se distingue | Según lo esperado (95 %) |
|---|---:|---:|---:|---:|---:|---|
| 1 | 1 | 2 | 20 | 7 | 0 | 67 % (49 a 81) |
| 2 | 5 | 10 | 7 | 8 | 0 | 57 % (39 a 73) |
| 3 | 9 | 12 | 2 | 7 | 0 | 40 % (25 a 58) |
| 4 | 23 | 5 | 1 | 0 | 1 | 79 % (62 a 90) |
| 5 | 29 | 1 | 0 | 0 | 0 | 97 % (83 a 99) |

- Las clases 4 y 5 son dosel tupido en 52 de 60 puntos; las clases 1 a 3, en 15 de 90.
- Los 22 puntos con árboles secos están en las clases 1 a 3. No figuraban entre las respuestas esperadas, así que cuentan en
  contra del acuerdo. Es una observación posterior, que necesita su propia comprobación.
- Siete de los 11 puntos de la clase 1 de 2024-25 parecen manglar muerto inundado, todos en Jardines del Rey y en una misma
  foto de agosto de 2025.
- Las clases 2 y 3 son mezclas que las fotos no separan bien.
- Parte del desacuerdo de la clase 2 parece venir de las fotos: algunas de marzo de 2019 de Santa María y Caguanes tienen
  un tinte verde que hace parecer con hojas un dosel que, según Sentinel-2, tenía pocas (NDVI de 0,20 a 0,32 en abril de
  2019).

### Comparación con fuentes externas

Las etiquetas preliminares, antes de la revisión, frente a los mapas de manglar y al mapa mundial de altura del dosel de Meta
y WRI (versión 2, 1 m):

| Respuesta | Puntos | Manglar en GMW y WorldCover 2020 | Mediana del cuadro con árboles de 1 m o más |
|---|---:|---:|---:|
| Casi todo árboles | 67 | 61 | 89 % |
| Con huecos | 32 | 15 | 10 % |
| Casi sin árboles | 26 | 3 | 0 % |
| Árboles secos | 24 | 21 | 39 % |

El mapa de altura ve pocos árboles o ninguno en 24 de los 67 puntos de «casi todo árboles», 14 de ellos en torno a Cayo Santa
María y Caguanes; es probable que allí omita manglar bajo. Los árboles secos son coherentes con el elevado
porcentaje de árboles muertos que un estudio de campo atribuye a Irma en Caguanes [2]; otro trabajo estudia el efecto del
huracán en un manglar de Cayo Santa María [3].

### La corrección de los píxeles oscuros

Al examinar un punto de la clase 4 con arbustos dispersos sobre suelo mojado (NDVI 0,77, infrarrojo cercano 0,16) se planteó
la corrección del paso 6. El límite se eligió con 60 píxeles al azar por fila de 2024-25 y se comprobó con otros 60 de 2019-20,
en Zapata y el Gran Humedal. Porcentaje de cuadros de 30 m con más de la mitad cubierta por árboles de 1 m o más:

| Grupo de píxeles | 2024-25 (elección) | 2019-20 (comprobación) |
|---|---:|---:|
| Clase 3 | 18 % | 15 % |
| Clase 4, infrarrojo cercano menor de 0,16 | 30 % | 15 % |
| Clase 4, de 0,16 a 0,18 | 55 % | 45 % |
| Clase 4, mayor de 0,18 | 53 a 60 % | 45 a 57 % |
| Clase 5 | 82 % | 82 % |

- Con la corrección, la parte tupida es del 80, 80 y 79 % en Zapata (82, 81 y 83 % sin ella) y del 44, 55 y 60 % en el norte (47,
  56 y 61 %). El mayor cambio en una zona es de 5 puntos, y las conclusiones por zona no varían.
- La tabla de la comprobación y `health_check.png` usan las clases anteriores a la corrección; un solo punto pasaría de la
  clase 4 a la 3.
- El mapa de altura tiene una sola fecha por lugar y omite árboles, así que sirve para comparar filas, no para medir cuánto
  de una clase es arbolado.

## Limitaciones

- **No todos los píxeles podían salir en el sorteo.** Solo entraron los que tienen una foto de una fecha cercana (23 a 38 % de
  los candidatos de cada clase) y están rodeados de píxeles de su misma clase (33 a 37 % en la clase 1; 58 a 90 % en las
  demás). El acuerdo medido vale para esas zonas homogéneas; en los bordes entre clases puede ser menor.
- **Una foto muestra cobertura y árboles secos, no humedad ni clorofila**, y no permite separar la clase 4 de la 5.
- **La clase 4 incluye manglar bajo**: tiene bastantes menos árboles que la 5 en el mapa de altura, y el 21 % de sus píxeles
  tiene una probabilidad menor del 60 %.
- **Los nombres de los grupos describen lo más frecuente en las fotos**, no cada píxel. «Ralo o dañado» no distingue un
  manglar dañado de uno ralo por naturaleza.
- **Un cambio que afecte por igual al manglar y a la otra vegetación desaparece** en el paso 2, y uno que afecte solo a la otra
  vegetación pasa al manglar con el signo contrario. En los cayos del norte hay pocos píxeles de control.
- **Solo se mide el manglar presente en cada mapa**: el que murió y no volvió es pérdida de superficie, en la etapa 5.
- **No hay una temporada anterior a Irma**, así que se describe el estado posterior, no el daño.
- **Queda bruma tenue en el norte en 2017-18**, por debajo del límite. Conviene mirar `assessed_pct` y dar más peso a las
  otras dos temporadas.

## Referencias

1. Turner et al. (2023). Extent, Severity, and Temporal Patterns of Damage to Cuba's Ecosystems following Hurricane Irma.
   *Remote Sensing*, 15(10), 2495. https://doi.org/10.3390/rs15102495
2. Hernández López, N. V. et al. (2021). El ecosistema de Manglar del Parque Nacional Caguanes. *Revista de
   Investigaciones Marinas*, 41(2). https://doi.org/10.5281/zenodo.6578321
3. Mas-Castellanos et al. (2020). Efecto del huracán Irma en un manglar mixto de Cayo Santa María, Villa Clara, Cuba. *The
   Biologist (Lima)*, 18(1), 39-48. https://doi.org/10.24039/rtb2020181447
