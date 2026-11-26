
# =====================================================
# EJEMPLO 1: IMAGEN ORIGINAL Y ESPECTRO DE FRECUENCIA
# =====================================================

import matplotlib.pyplot as plt

from funciones_frecuencia_0139 import (
    cargar_imagen,
    obtener_espectro,
    guardar_grafica
)

# 1. Cargar imagen
imagen = cargar_imagen()

# 2. Calcular espectro
espectro = obtener_espectro(imagen)

# 3. Mostrar dimensiones
print("--- EJEMPLO 1 ---")
print("Imagen Rio.jpg cargada.")
print(f"Alto: {imagen.shape[0]}")
print(f"Ancho: {imagen.shape[1]}")

# 4. Crear figura
figura, ejes = plt.subplots(1, 2, figsize=(12, 6))

# 5. Imagen original
ejes[0].imshow(imagen, cmap="gray")
ejes[0].set_title("Imagen Original Rio.jpg")
ejes[0].axis("off")

# 6. Espectro de frecuencia
ejes[1].imshow(espectro, cmap="gray")
ejes[1].set_title("Espectro de Frecuencia")
ejes[1].axis("off")

plt.tight_layout()

# 7. Guardar y mostrar
guardar_grafica(figura, "01_imagen_y_espectro.png")

plt.show()
