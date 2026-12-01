# ¿Qué prendas confunde un clasificador de imágenes?

**Tomás Solís**

Entrené una red neuronal convolucional (CNN) para clasificar prendas y accesorios en diez categorías. Quería saber si la exactitud global bastaba para decidir qué etiquetas de un catálogo convendría revisar. En la prueba final, el modelo acertó en **9.036 de 10.000 imágenes (90,36 %)**. En camisas acertó en **658 de 1.000 (65,8 %)**.

## Dónde se equivoca

De las 1.000 camisas, la red etiquetó 170 como camisetas y 66 como pulóveres. Los abrigos fueron la segunda categoría más difícil, con 839 aciertos de 1.000. Si evaluara el modelo para un catálogo, empezaría revisando las confusiones entre camisas y camisetas. Antes de automatizar el etiquetado, repetiría la prueba con fotos reales de productos: Fashion-MNIST usa imágenes de solo 28 × 28 píxeles en escala de grises.

![Matriz de confusión de las diez categorías en el conjunto de prueba](matriz-confusion.png)

## Cómo elegí el modelo

Separé las imágenes en 48.000 para entrenamiento, 12.000 para validación y 10.000 para prueba. Comparé una CNN base, variantes de entrenamiento y regularización, y MobileNetV2. Elegí la CNN con Dropout y Batch Normalization por su exactitud en validación (90,87 %). En el notebook también exploré qué zonas de una imagen influyeron en la predicción mediante Grad-CAM.

[Ver el notebook con código y resultados](prendas.ipynb) · [Abrir en Google Colab](https://colab.research.google.com/github/tomsolisesp/clasificacion-prendas-ecommerce/blob/main/prendas.ipynb) · [Datos originales de Fashion-MNIST, Zalando Research](https://github.com/zalandoresearch/fashion-mnist)
