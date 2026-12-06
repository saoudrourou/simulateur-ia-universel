import os
import joblib
import numpy as np
import streamlit as st
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

# Configuration de la page
st.set_page_config(page_title="Estimateur Immobilier", page_icon="🏠", layout="centered")

# Chargement ou création automatique du modèle
@st.cache_resource
def charger_modele():
    fichier = "modele_xgboost_immo.joblib"
    if not os.path.exists(fichier):
        data = fetch_california_housing()
        X_train, _, y_train, _ = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        m = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)
        m.fit(X_train, y_train)
        joblib.dump(m, fichier, compress=3)
    return joblib.load(fichier)

modele = charger_modele()

# Coordonnées des grandes villes de Californie
VILLES = {
    "San Francisco": (37.77, -122.42),
    "Los Angeles": (34.05, -118.24),
    "San Diego": (32.72, -117.16),
    "San Jose (Silicon Valley)": (37.34, -121.89),
    "Sacramento": (38.58, -121.49),
    "Fresno (Intérieur des terres)": (36.74, -119.79),
    "Position personnalisée (Curseurs)": None,
}

# En-tête
st.title("🏠 Estimateur de Prix Immobilier")
st.write("Sélectionnez une ville ou ajustez les caractéristiques du logement :")

# Sélecteur de ville
ville_choisie = st.selectbox("📍 Localisation rapide", list(VILLES.keys()))

col1, col2 = st.columns(2)

with col1:
    med_inc = st.slider("Revenu médian (en 10k $)", min_value=0.5, max_value=15.0, value=5.5, step=0.1)
    house_age = st.slider("Âge médian des maisons (ans)", min_value=1, max_value=52, value=25)
    ave_rooms = st.slider("Nombre moyen de pièces", min_value=1.0, max_value=15.0, value=6.2, step=0.1)
    ave_bedrms = st.slider("Nombre moyen de chambres", min_value=0.5, max_value=5.0, value=1.05, step=0.05)

with col2:
    population = st.slider("Population du quartier", min_value=10, max_value=10000, value=1200, step=50)
    ave_occup = st.slider("Occupants moyens par logement", min_value=1.0, max_value=10.0, value=2.8, step=0.1)

    if VILLES[ville_choisie] is not None:
        latitude, longitude = VILLES[ville_choisie]
        st.info(f"Coordonnées de **{ville_choisie}** :\nLatitude `{latitude}` | Longitude `{longitude}`")
    else:
        latitude = st.slider("Latitude (Californie)", min_value=32.5, max_value=42.0, value=37.85, step=0.05)
        longitude = st.slider("Longitude (Californie)", min_value=-124.3, max_value=-114.3, value=-122.25, step=0.05)

# Calcul de la prédiction
entrees = np.array([[med_inc, house_age, ave_rooms, ave_bedrms, population, ave_occup, latitude, longitude]])
prix_dollars = modele.predict(entrees)[0] * 100_000
prix_median_californie = 206_855
difference = prix_dollars - prix_median_californie

# Affichage du résultat avec comparaison au marché
st.divider()
res_col1, res_col2 = st.columns(2)
res_col1.metric(
    label="💰 Prix immobilier estimé",
    value=f"{prix_dollars:,.0f} $",
    delta=f"{difference:+,.0f} $ vs moyenne Californie",
)
res_col2.metric(
    label="💶 Équivalent approximatif en Euros",
    value=f"{prix_dollars * 0.92:,.0f} €",
)

# Carte interactive zoomée sur la ville
st.map({"lat": [latitude], "lon": [longitude]}, zoom=9)
