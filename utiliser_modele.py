import joblib
import numpy as np

# 1. Chargement instantané du modèle depuis le fichier
modele_charge = joblib.load("modele_xgboost_immo.joblib")
print("Modèle chargé avec succès !")

# 2. Exemple de nouvelle maison à estimer
# Ordre des 8 variables : [MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]
nouvelle_maison = np.array([[5.5, 25.0, 6.2, 1.05, 1200.0, 2.8, 37.85, -122.25]])

# 3. Prédiction directe
prix_estime = modele_charge.predict(nouvelle_maison)[0]
print(f"Prix immobilier estimé : {prix_estime * 100_000:,.0f} $")
