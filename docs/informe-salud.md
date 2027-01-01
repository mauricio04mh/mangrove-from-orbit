# Etapa 6. Salud del manglar por zonas

El método detallado y todas las tablas están en `docs/health.md`.

## Resumen

Esta etapa describe el estado de la copa del manglar en las dos regiones del proyecto y en tres temporadas secas: 2017-18,
2019-20 y 2024-25.

- **La Ciénaga de Zapata está estable**: cerca del 80 % de su manglar es tupido en las tres temporadas.
- **El norte de Sancti Spíritus y Ciego de Ávila mejora**: la parte tupida pasa del 44 al 55 y al 60 %. Entre 2019-20 y
  2024-25, las dos temporadas con imágenes limpias, solo crece en el Gran Humedal del Norte.
- **Los cayos del norte siguen mayormente ralos o dañados**: en 2024-25 solo es tupida alrededor de una cuarta parte de su
  manglar (25 % en Santa María y Caguanes y 23 % en Jardines del Rey).

La mejora del norte es compatible con una recuperación tras el huracán Irma (septiembre de 2017), pero no la demuestra: no
hay una temporada anterior al huracán con la que comparar.

## Qué se mide y qué no

Medimos una **salud relativa**: cuán verde, húmeda y tupida se ve la copa desde el satélite, en comparación con el resto del
manglar de su región. No es salud ecológica, que exige medir en el terreno especies, suelo, agua y regeneración. Un manglar
enano, por ejemplo, es ralo por naturaleza y puede estar sano.

## Datos y método

Usamos los compuestos Sentinel-2 de las tres temporadas (10 m por píxel), en 49 bloques de unos 10 × 10 km, y el manglar de
los mapas filtrados de la etapa 5. El procedimiento tiene cinco pasos:

1. **Quitar la bruma.** Se descartan los píxeles con aspecto de bruma o nube, porque la bruma hace parecer menos verde una
   copa sana. En 2017-18 se pudo evaluar el 94 % del manglar del norte; en los demás casos, el 98 % o más.
2. **Igualar las imágenes.** La luz y las fechas cambian de una temporada a otra. Esa diferencia se mide en la vegetación
   que no es manglar y se corrige, para no confundir un cambio de la imagen con uno del manglar.
3. **Agrupar los píxeles.** Con siete índices de vegetación y humedad, un modelo no supervisado (componentes principales y
   mezcla de gaussianas) separa cinco clases, de la menos verde a la más verde. Son las mismas para todas las temporadas.
4. **Corregir los píxeles oscuros.** Sobre suelo oscuro y mojado, unas matas sueltas pueden dar índices de manglar tupido.
   Si el infrarrojo cercano es menor de 0,16, el píxel pasa de «tupido» a «ralo o dañado».
5. **Unir las clases en tres grupos**, los que se distinguen en fotos de alta resolución: **tupido** (clases 4 y 5), **ralo o
   dañado** (2 y 3) y **agua o manglar muerto inundado** (1).

Los intervalos son del 95 % y se obtienen remuestreando los bloques, porque los píxeles vecinos se parecen entre sí. No incluyen
la duda sobre cómo se igualan las imágenes en el paso 2.

## Resultados

**Tabla 1.** Porcentaje del manglar evaluado que está tupido, con su intervalo del 95 %.

| Zona | 2017-18 | 2019-20 | 2024-25 |
|---|---|---|---|
| **Zapata, total** | **80 %** (75-85) | **80 %** (74-85) | **79 %** (74-85) |
| Broa y centro de la Ciénaga | 93 % (89-96) | 92 % (89-96) | 92 % (89-96) |
| Oeste de la península | 80 % (75-87) | 80 % (72-87) | 81 % (74-87) |
| Costa sur y bahía de Cochinos | 68 % (60-73) | 68 % (59-74) | 67 % (59-73) |
| **Norte, total** | **44 %** (28-56) | **55 %** (40-67) | **60 %** (43-74) |
| Gran Humedal del Norte | 62 % (51-71) | 78 % (74-82) | 87 % (83-90) |
| Cayos de Santa María y Caguanes | 20 % (8-29) | 27 % (20-36) | 25 % (20-33) |
| Jardines del Rey (3 bloques) | 8 % (2-15) | 22 % (11-42) | 23 % (8-42) |

![Porcentaje de manglar tupido por zona](../reports/figures/health_by_zone.png)

**Figura 1.** Parte del manglar que está tupida, por zona y temporada.

### Ciénaga de Zapata

No se aprecia ningún cambio que podamos distinguir de cero. Las tres zonas se mantienen casi iguales, y las pequeñas subidas
y bajadas del verdor dependen de cómo se igualen las imágenes. La Broa y el centro de la Ciénaga son lo más tupido (92-93 %) y
la costa sur, lo menos (67-68 %).

![Mapa de Zapata](../reports/figures/health_map_zapata.png)

**Figura 2.** Estado del manglar en la Ciénaga de Zapata.

### Norte de Sancti Spíritus y Ciego de Ávila

- **Gran Humedal del Norte:** la parte tupida pasa del 62 al 78 y al 87 %. Es la mejora más clara.
- **Cayos de Santa María y Caguanes:** el manglar se ve más verde en cada temporada, pero no más tupido desde 2019-20 (27 y
  25 %).
- **Jardines del Rey:** sube del 8 al 22 % entre las dos primeras temporadas y después no cambia (23 %). Son solo 3 bloques y
  el intervalo es muy ancho.

![Mapa del norte](../reports/figures/health_map_norte.png)

**Figura 3.** Estado del manglar en el norte.

Los intervalos del total del norte son anchos porque sus zonas son muy distintas entre sí. Si se compara cada píxel consigo mismo,
el cambio de 2017-18 a 2024-25 sí se distingue de cero: +0,88 (de +0,68 a +1,13), medido en desviaciones de la copa típica de la
región.

**¿Mejora el manglar o cambian las imágenes?** El compuesto de 2017-18 del norte tiene bruma y por eso el periodo más fiable
es de 2019-20 a 2024-25, igual que en la etapa 5. La bruma, sin embargo, no parece explicarlo todo. En los píxeles más limpios
del Gran Humedal, el infrarrojo cercano del manglar sube de 0,20 a 0,27 entre 2017-18 y 2019-20, mientras que el del resto de
la vegetación apenas pasa de 0,29 a 0,30. Entre esas dos temporadas, el verdor y la humedad suben en las tres zonas del norte
con todas las correcciones que no se miden sobre el propio manglar. Desde 2019-20 la subida es menor y menos segura.

Las etapas 5 y 6 no se contradicen: la 5 mide **cuánto** manglar hay y la 6, **cómo está** el que hay.

**Relación con el huracán Irma.** Un estudio de la costa norte de Cuba encontró daños en la mayor parte de sus manglares y
humedales, con pérdidas que tardaron hasta 17 meses en manifestarse [1]. Nuestra primera temporada es posterior al huracán.
Por eso podemos hablar de una mejora compatible con la recuperación, pero no medir el daño ni saber si se volvió al estado
anterior.

## Comprobación con fotos

Se eligieron al azar 30 puntos de cada clase, 150 en total. En fotos de alta resolución (alrededor de 1 m) se anotó cuánto
árbol había en un cuadro de 30 m, sin ver la clase. Lo esperado para cada clase se escribió antes de responder.

**Esta comprobación es provisional**: es un etiquetado automático preliminar, revisado solo en parte a mano. Las fotos
de los 150 puntos están en el anexo de `docs/informe-salud.pdf`.

**Tabla 2.** Lo que se vio en los 30 puntos de cada clase.

| Clase | Grupo | Casi todo árboles | Árboles con huecos | Casi sin árboles | Árboles secos | No se distingue |
|---|---|---:|---:|---:|---:|---:|
| 5 | tupido | 29 | 1 | 0 | 0 | 0 |
| 4 | tupido | 23 | 5 | 1 | 0 | 1 |
| 3 | ralo o dañado | 9 | 12 | 2 | 7 | 0 |
| 2 | ralo o dañado | 5 | 10 | 7 | 8 | 0 |
| 1 | agua o muerto inundado | 1 | 2 | 20 | 7 | 0 |

- **El grupo tupido es el mejor respaldado:** 52 de sus 60 puntos se ven casi cubiertos de árboles, frente a 15 de los otros 90.
- **Las clases 2 y 3 son mezclas** de manglar abierto, manglar seco y suelo; por eso el grupo se llama «ralo o dañado».
- **Los 22 puntos con árboles secos están en las clases 1 a 3.** Es una observación posterior, que habría que
  comprobar con puntos nuevos.

![Comprobación con fotos](../reports/figures/health_check.png)

**Figura 4.** Lo que se vio en las fotos de cada clase.

La corrección de los píxeles oscuros se probó con un mapa mundial de altura de los árboles, que no intervino en las clases. El
límite se eligió con una muestra de píxeles y se confirmó con otra. En la segunda, solo el 15 % de los cuadros oscuros de la
clase 4 tenía más de la mitad cubierta de árboles, igual que en la clase 3; en el resto de la clase 4 era entre el 45 y el 57 %, y en
la clase 5, el 82 %. Con la corrección, ninguna zona cambia más de unos 5 puntos.

## Límites

- **«Tupido» no significa «bosque alto» ni «sano».** La clase 4 incluye también manglar bajo.
- **«Ralo o dañado» no distingue** entre un manglar dañado y uno ralo por naturaleza.
- **El manglar que murió y desapareció no se cuenta aquí**: es pérdida de superficie y corresponde a la etapa 5.
- **Un cambio del clima que afecte por igual a toda la vegetación no se ve**, porque el paso 2 lo elimina.
- **Tres temporadas no describen lo que pasó entre ellas.**

## Conclusiones

1. Zapata mantiene un manglar mayormente tupido y sin cambios apreciables.
2. El norte parte de peor estado y mejora, sobre todo en el Gran Humedal.
3. Los cayos de Santa María y Caguanes y Jardines del Rey son las zonas con menos manglar tupido y donde más útil sería una
   visita de campo.
4. El mapa separa bien lo tupido del resto, pero no sirve para diagnosticar por qué un manglar está ralo.

## Referencias

[1] Turner et al. (2023). Extent, Severity, and Temporal Patterns of Damage to Cuba's Ecosystems following Hurricane Irma.
*Remote Sensing* 15(10):2495. https://doi.org/10.3390/rs15102495
