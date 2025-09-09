from tensorflow.keras.models import load_model
import cv2
import numpy as np

model = load_model("modelo.h5")
img = cv2.imread("casilla_25.png")    
img = cv2.resize(img, (128,128))
img = img.astype("float32") / 255.0
img = np.expand_dims(img, axis=0)    
pred = model.predict(img)
confianza = np.max(pred)
clase_idx = np.argmax(pred)

clases = ["alfil_blanco", "alfil_negro","caballo_blanco","caballo_negro","peon_blanco","peon_negro","rey_blanco","rey_negro","reyna_blanco","reyna_negro","torre_blanco","torre_negro","vacio"]
print("🔮 Predicción:", clases[clase_idx])
print(f"📊 Nivel de confianza: {confianza*100:.2f}%")
