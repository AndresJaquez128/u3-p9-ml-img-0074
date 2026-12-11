# Jaquez Andres NC = 0074 | Fecha 2/12/2026
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

print("==========================================================")
print("Jaquez Andres NC = 0074 | Fecha 2/12/2026")
print("Práctica: Detección de Fraude Bancario (Semisupervisado)")
print("==========================================================\n")

# --------------------------------------------------
# PASO 2: Simulación del Dataset Bancario
# --------------------------------------------------
os.makedirs("datos", exist_ok=True)
np.random.seed(42)

# Generamos 100 transacciones: 80 normales y 20 fraudulentas (ocultas para el modelo)
monto_normal = np.random.normal(loc=150, scale=60, size=80).clip(10, 400)
hora_normal = np.random.normal(loc=14, scale=3, size=80).clip(8, 21)

monto_fraude = np.random.normal(loc=1800, scale=400, size=20).clip(900, 3000)
hora_fraude = np.random.normal(loc=3, scale=1.5, size=20).clip(0, 6)

# Unimos todos los datos
montos = np.concatenate([monto_normal, monto_fraude])
horas = np.concatenate([hora_normal, hora_fraude])
etiquetas_reales = np.array([0]*80 + [1]*20)  # 0 = Normal, 1 = Fraude

# Simulamos la realidad: ocultamos el 90% de las etiquetas asignándoles -1
etiquetas_semisupervisadas = np.full(100, -1)
indices_conocidos = [0, 1, 2, 3, 4, 80, 81, 82, 83, 84]  # Solo 5 normales y 5 fraudes auditados
etiquetas_semisupervisadas[indices_conocidos] = etiquetas_reales[indices_conocidos]

df = pd.DataFrame({
    "Transaccion_ID": [f"TX-0074-{i:03d}" for i in range(1, 101)],
    "Monto_USD": np.round(montos, 2),
    "Hora_Dia": np.round(horas, 1),
    "Etiqueta_Conocida": etiquetas_semisupervisadas
})

df.to_csv("datos/transacciones_0074.csv", index=False)

print("--- RESUMEN DE ETIQUETAS INICIALES (0074) ---")
print(df["Etiqueta_Conocida"].value_counts().rename({-1: "Sin Etiquetar (-1)", 0: "Normal (0)", 1: "Fraude (1)"}))

# --------------------------------------------------
# PASO 3: Escalado de Características
# --------------------------------------------------
X = df[["Monto_USD", "Hora_Dia"]]
y_semi = df["Etiqueta_Conocida"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# --------------------------------------------------
# PASO 4: Configuración y Entrenamiento Semisupervisado
# --------------------------------------------------
# RETO 2 - ANÁLISIS DEL UMBRAL (THRESHOLD):
# - Con threshold=0.85: El modelo exige 85% de seguridad, logrando un equilibrio ideal entre iteraciones y precisión.
# - Con threshold=0.99: El modelo se vuelve extremadamente estricto. Realiza menos o más iteraciones lentas porque casi ningún dato alcanza el 99% de confianza, dejando muchos registros sin auto-etiquetar (conservador).
# - Con threshold=0.60: El modelo es muy permisivo y termina en 1 sola iteración, pero corre el riesgo de asignar etiquetas falsas (ruido) si se equivoca en predicciones dudosas.

modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

print("\n--- INICIANDO AUTO-ENTRENAMIENTO (0074) ---")
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "Legítima", 1: "FRAUDE DETECTADO"})

# Guardamos la tabla final con resultados
df.to_csv("datos/transacciones_clasificadas_0074.csv", index=False)

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO (0074) ---")
print(df["Estado_Final"].value_counts())

print("\n--- TABLA DE EJEMPLOS DE FRAUDES DESCUBIERTOS AUTOMATICAMENTE (0074) ---")
print(df[(df["Etiqueta_Conocida"] == -1) & (df["Prediccion_Final"] == 1)][["Transaccion_ID", "Monto_USD", "Hora_Dia", "Estado_Final"]].head(8))

# --------------------------------------------------
# RETO 1: Evaluación de la Precisión Real
# --------------------------------------------------
precision = accuracy_score(etiquetas_reales, df["Prediccion_Final"]) * 100
print("\n--- RETO 1: PRECISIÓN DEL MODELO (0074) ---")
print(f"Precisión real alcanzada usando solo el 10% de datos etiquetados: {precision:.2f}%")

# --------------------------------------------------
# PASO 5: Visualización de Resultados (Antes vs. Después)
# --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Lo que sabía el banco al principio
sns.scatterplot(
    data=df, x="Hora_Dia", y="Monto_USD",
    hue="Etiqueta_Conocida", palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=90, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (90% Sin Etiquetar) - NC 0074")
axes[0].set_xlabel("Hora del Día (0 - 24 hrs)")
axes[0].set_ylabel("Monto de Transacción ($ USD)")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df, x="Hora_Dia", y="Monto_USD",
    hue="Estado_Final", palette={"Legítima": "dodgerblue", "FRAUDE DETECTADO": "crimson"},
    s=90, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado - Jaquez Andres 0074")
axes[1].set_xlabel("Hora del Día (0 - 24 hrs)")
axes[1].set_ylabel("Monto de Transacción ($ USD)")

plt.tight_layout()
plt.show()

# --------------------------------------------------
# RETO 3: Evaluador en Tiempo Real por Teclado
# --------------------------------------------------
print("\n==========================================================")
print("--- RETO 3: EVALUADOR DE TRANSACCIONES EN TIEMPO REAL (0074) ---")
try:
    monto_usuario = float(input("Ingresa el monto de la transacción en USD (ej. 2100): "))
    hora_usuario = float(input("Ingresa la hora del día en formato 0 a 24 (ej. 2.5): "))

    # Preparamos y escalamos el dato ingresado igual que los datos de entrenamiento
    nueva_tx = pd.DataFrame([[monto_usuario, hora_usuario]], columns=["Monto_USD", "Hora_Dia"])
    nueva_tx_escalada = scaler.transform(nueva_tx)

    prediccion_tx = modelo_semisupervisado.predict(nueva_tx_escalada)[0]
    probabilidades = modelo_semisupervisado.predict_proba(nueva_tx_escalada)[0]

    print(f"\nResultado para transacción de ${monto_usuario:.2f} USD a las {hora_usuario} hrs:")
    if prediccion_tx == 1:
        print(f"🚨 ALERTA DE SEGURIDAD: TARJETA BLOQUEADA (Probabilidad de fraude: {probabilidades[1]*100:.1f}%)")
    else:
        print(f"✅ TRANSACCIÓN APROBADA: Movimiento legítimo (Confianza: {probabilidades[0]*100:.1f}%)")
except ValueError:
    print("Error: Por favor ingresa valores numéricos válidos.")

print("\n==========================================================")
print("Jaquez Andres NC = 0074 | Fecha 2/12/2026")
print("==========================================================")