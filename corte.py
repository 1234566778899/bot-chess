import pyautogui
import time
from PIL import Image

# while True:
#     pyautogui.mouseInfo()
time.sleep(2)

# Captura de pantalla de la región del tablero
region = (227, 153, 804, 804) 
screenshot = pyautogui.screenshot(region=region)
screenshot.save("tb.png")

# Abrir la imagen guardada
img = Image.open("tb.png")
w, h = img.size
cell_w, cell_h = w // 8, h // 8  # tamaño de cada casilla

# Cortar en 8x8 = 64 casillas
count = 0
for i in range(8):
    for j in range(8):
        x1, y1 = j * cell_w, i * cell_h
        x2, y2 = (j+1) * cell_w, (i+1) * cell_h
        casilla = img.crop((x1, y1, x2, y2))
        casilla.save(f"casilla_{i}{j}.png")
        count += 1

print(f"✅ Se han guardado {count} casillas individuales")
