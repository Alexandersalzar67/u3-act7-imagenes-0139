
# =====================================================
# EJEMPLO 3: SOBEL Y EN EL DOMINIO DE LA FRECUENCIA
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

# 2. Crear kernel Sobel Y
sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype=np.float32)

# 3. Aplicar filtro en frecuencia
resultado_y = aplicar_filtro_frecuencia(
    imagen, sobel_y
)

# 4. Calcular espectro
espectro_y = obtener_espectro(resultado_y)

# 5. Normalizar resultado
imagen_y_normalizada = normalizar_visualizacion(
    resultado_y
)

print("--- EJEMPLO 3 ---")
print("Filtro Sobel Y aplicado correctamente.")

# 6. Mostrar resultados
figura, ejes = plt.subplots(1, 3, figsize=(15, 5))

ejes[0].imshow(imagen, cmap="gray")
ejes[0].set_title("Imagen Original Rio.jpg")
ejes[0].axis("off")

ejes[1].imshow(espectro_y, cmap="gray")
ejes[1].set_title("Espectro Sobel Y")
ejes[1].axis("off")

ejes[2].imshow(imagen_y_normalizada, cmap="gray")
ejes[2].set_title("Sobel Y - Bordes Horizontales")
ejes[2].axis("off")

plt.tight_layout()

guardar_grafica(figura, "03_sobel_y.png")

plt.show()
