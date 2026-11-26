
# =====================================================
# EJEMPLO 2: SOBEL X EN EL DOMINIO DE LA FRECUENCIA
# =====================================================

import numpy as np
import matplotlib.pyplot as plt

from funciones_frecuencia_0139 import (
    cargar_imagen,
    obtener_espectro,
    aplicar_filtro_frecuencia,
    normalizar_visualizacion,
    guardar_grafica
)

# 1. Cargar imagen
imagen = cargar_imagen()

# 2. Crear kernel Sobel X
sobel_x = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float32)

# 3. Aplicar filtro en frecuencia
resultado_x = aplicar_filtro_frecuencia(
    imagen, sobel_x
)

# 4. Calcular espectro
espectro_x = obtener_espectro(resultado_x)

# 5. Normalizar resultado
imagen_x_normalizada = normalizar_visualizacion(
    resultado_x
)

print("--- EJEMPLO 2 ---")
print("Filtro Sobel X aplicado correctamente.")

# 6. Mostrar resultados
figura, ejes = plt.subplots(1, 3, figsize=(15, 5))

ejes[0].imshow(imagen, cmap="gray")
ejes[0].set_title("Imagen Original Rio.jpg")
ejes[0].axis("off")

ejes[1].imshow(espectro_x, cmap="gray")
ejes[1].set_title("Espectro Sobel X")
ejes[1].axis("off")

ejes[2].imshow(imagen_x_normalizada, cmap="gray")
ejes[2].set_title("Sobel X - Bordes Verticales")
ejes[2].axis("off")

plt.tight_layout()

guardar_grafica(figura, "02_sobel_x.png")

plt.show()
