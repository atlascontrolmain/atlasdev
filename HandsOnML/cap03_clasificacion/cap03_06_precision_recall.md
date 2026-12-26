# cap03_06_precision_recall: precisión, recall y F1 (teoría)

**Qué hace el script:** a partir de la matriz de confusión, calcula precisión, recall y F1 del detector de 5.

## Las medidas

| Medida | Pregunta | Fórmula | Resultado |
|---|---|---|---|
| Exactitud | De todas las imágenes, ¿en cuántas acertó? | (TP + TN) / total | 95.7 % |
| **Precisión** | De las que dijo "es 5", ¿cuántas sí eran? | TP / (TP + FP) = 3,530 / 4,217 | **83.7 %** |
| **Recall** (exhaustividad) | De todos los 5 que había, ¿cuántos encontró? | TP / (TP + FN) = 3,530 / 5,421 | **65.1 %** |
| **F1** | ¿Son altas las dos? | 2 × (P × R) / (P + R) | **0.7325** |

La exactitud se ve mejor porque casi todo es "no 5" y eso es fácil de acertar.

## Por qué no basta una sola

Un clasificador que dice "es 5" una sola vez, en la imagen de la que está más seguro, y acierta, tiene 100 % de precisión. Su recall es 1 / 5,421 = 0.02 %. No sirve.

**F1** usa la media armónica, que se acerca al valor más bajo. Solo sale alta si precisión y recall son altas.

## Cuál me importa más

Depende de qué error sale más caro:

| Caso | Error caro | Priorizo |
|---|---|---|
| Videos seguros para niños | FP: pasa un video malo | Precisión |
| Detectar ladrones | FN: se escapa un ladrón | Recall |

## Compromiso precisión/recall

- **Modelo más exigente para decir "sí":** normalmente sube la precisión y baja el recall.
- **Modelo menos exigente:** sube el recall y normalmente baja la precisión.

Esa exigencia es el **umbral de decisión**.

## Mis dudas y correcciones

| Lo que pensé | Lo correcto |
|---|---|
| 84 % es la probabilidad de que diga "es 5" | Es la proporción de aciertos cuando ya dijo "es 5" |
| El recall es una parte de ese 84 % | Se calcula sobre todos los 5 reales, otro grupo |
| La precisión es como el error relativo | Es una proporción de aciertos; no mide por cuánto se falló |
| La única predicción positiva es un componente del vector | Es una instancia: una imagen completa |

**Siguiente:** umbral de decisión.
