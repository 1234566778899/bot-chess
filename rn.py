import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1. Cargar dataset (ejemplo simulado)
# -----------------------------
data = pd.DataFrame({
    'TV': [2000, 2500, 1500, 3000, 1000],
    'Radio': [500, 700, 300, 800, 200],
    'Precio': [10, 9, 12, 8, 11],
    'Ventas': [150, 170, 120, 200, 100]
})

X = data[['TV', 'Radio', 'Precio']].values
y = data['Ventas'].values

# -----------------------------
# 2. Escalar datos (opcional pero recomendado)
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 3. Separar train/test
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# -----------------------------
# 4. Definir la red neuronal
# -----------------------------
model = Sequential()
model.add(Dense(16, input_dim=3, activation='relu'))  # capa oculta 1
model.add(Dense(8, activation='relu'))                # capa oculta 2
model.add(Dense(1, activation='linear'))             # salida (regresión)

# -----------------------------
# 5. Compilar
# -----------------------------
model.compile(optimizer='adam', loss='mean_squared_error')

# -----------------------------
# 6. Entrenar
# -----------------------------
model.fit(X_train, y_train, epochs=200, batch_size=2, verbose=1)

# -----------------------------
# 7. Predecir
# -----------------------------
y_pred = model.predict(X_test)
print("Predicciones:", y_pred.flatten())
print("Valores reales:", y_test)
