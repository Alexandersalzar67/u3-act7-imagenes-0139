

# =====================================================
# ARCHIVO: funciones_frecuencia_0139.py
# PROPOSITO: Funciones compartidas para procesamiento
# de imagen en el dominio de la frecuencia
# IMAGEN: Rio.jpg
# =====================================================

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt


# 1. CARGAR IMAGEN
def cargar_imagen():
    """Carga Rio.jpg en escala de grises."""

    carpeta = os.path.dirname(os.path.abspath(__file__))
    ruta = os.path.join(carpeta, "Rio.jpg")

    print("Buscando imagen:", ruta)

    imagen = cv2.imread(ruta, cv2.IMREAD_GRAYSCALE)

    if imagen is None:
        raise FileNotFoundError(
            "No se encontro Rio.jpg dentro de codigopy-0139"
        )

    print("Imagen Rio.jpg cargada correctamente.")

    return imagen


# 2. OBTENER ESPECTRO
def obtener_espectro(imagen):
    """Calcula la Transformada de Fourier."""

    f_transform = np.fft.fft2(imagen)

    f_shift = np.fft.fftshift(f_transform)

    espectro = 20 * np.log(np.abs(f_shift) + 1)

    return espectro


# 3. APLICAR FILTRO EN FRECUENCIA
def aplicar_filtro_frecuencia(imagen, kernel):
    """
    Aplica un kernel en el dominio de la frecuencia
    utilizando el Teorema de la Convolucion.
    """

    # Calcular relleno según el tamaño del kernel
    pad_r = kernel.shape[0] // 2
    pad_c = kernel.shape[1] // 2

    imagen_padded = np.pad(
        imagen,
        ((pad_r, pad_r), (pad_c, pad_c)),
        mode="reflect"
    )

    rows, cols = imagen_padded.shape

    # Crear kernel del tamaño de la imagen
    kernel_padded = np.zeros(
        (rows, cols),
        dtype=np.float32
    )

    k_rows, k_cols = kernel.shape

    start_r = (rows - k_rows) // 2
    start_c = (cols - k_cols) // 2

    kernel_padded[
        start_r:start_r+k_rows,
        start_c:start_c+k_cols
    ] = kernel

    # Centrar el kernel en el origen
    kernel_shifted = np.fft.ifftshift(kernel_padded)

    # Transformadas de Fourier
    fft_img = np.fft.fft2(imagen_padded)
    fft_kernel = np.fft.fft2(kernel_shifted)

    # Multiplicación en frecuencia
    resultado_fft = fft_img * fft_kernel

    # Transformada inversa
    resultado = np.real(
        np.fft.ifft2(resultado_fft)
    )

    # Eliminar el padding
    resultado = resultado[
        pad_r:rows-pad_r if pad_r else rows,
        pad_c:cols-pad_c if pad_c else cols
    ]

    return resultado


# 4. NORMALIZAR IMAGEN
def normalizar_visualizacion(imagen):
    """Normaliza las respuestas para visualizarlas."""

    imagen_abs = np.abs(imagen)

    imagen_normalizada = cv2.normalize(
        imagen_abs,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return imagen_normalizada.astype(np.uint8)


# 5. GUARDAR GRAFICAS
def guardar_grafica(figura, nombre_archivo):
    """Guarda las graficas en resultados-img-0139."""

    carpeta_proyecto = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    carpeta = os.path.join(
        carpeta_proyecto,
        "resultados-img-0139"
    )

    os.makedirs(carpeta, exist_ok=True)

    ruta = os.path.join(carpeta, nombre_archivo)

    figura.savefig(
        ruta,
        dpi=150,
        bbox_inches="tight"
    )

    print("Imagen guardada correctamente en:", ruta)


# 6. PRUEBA DEL ARCHIVO
if __name__ == "__main__":

    print("================================")
    print("PROCESAMIENTO DE IMAGENES")
    print("================================")

    imagen = cargar_imagen()

    print("Alto:", imagen.shape[0])
    print("Ancho:", imagen.shape[1])
    print("Tipo:", imagen.dtype)

    print("PROGRAMA EJECUTADO CORRECTAMENTE")
