import pyautogui
import time
from PIL import Image
from tensorflow.keras.models import load_model
import cv2
import numpy as np

time.sleep(2)
region = (238, 185, 776, 776)  
screenshot = pyautogui.screenshot(region=region)
screenshot.save("tb.png")
print('screen...')
model = load_model("modelo.h5")
clases = ["alfil_blanco", "alfil_negro","caballo_blanco","caballo_negro","peon_blanco","peon_negro","rey_blanco","rey_negro","reyna_blanco","reyna_negro","torre_blanco","torre_negro","vacio"]
img = Image.open("tb.png")
w, h = img.size
cell_w, cell_h = w // 8, h // 8  

for i in range(8):
    for j in range(8):
        x1, y1 = j * cell_w, i * cell_h
        x2, y2 = (j+1) * cell_w, (i+1) * cell_h
        casilla = img.crop((x1, y1, x2, y2))
        casilla = np.array(casilla)             # PIL → NumPy
        casilla = cv2.cvtColor(casilla, cv2.COLOR_RGB2BGR)  # asegurar formato
        casilla = cv2.resize(casilla, (128,128))
        cv2.imwrite(f'casilla_{i}{j}.png',casilla)
        casilla = casilla.astype("float32") / 255.0
        casilla = np.expand_dims(casilla, axis=0)    
        pred = model.predict(casilla)
        clase_idx = np.argmax(pred)
        print(f"🔮 Predicción{i}{j}:", clases[clase_idx])
