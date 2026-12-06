import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

# 1. Chargement et séparation des données
data = fetch_california_housing()
noms_variables = np.array(data.feature_names)

X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

# 2. Définition des deux modèles
modeles = {
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42
    ),
}

# 3. Calcul et affichage de l'importance par permutation
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)

for ax, (nom, modele) in zip(axes, modeles.items()):
    modele.fit(X_train, y_train)

    # Mélange chaque colonne 10 fois sur X_test pour mesurer la baisse du R²
    resultat = permutation_importance(
        modele, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )

    # Tri par importance moyenne croissante
    indices_tries = resultat.importances_mean.argsort()

    # Boîte à moustaches (montre la moyenne et la variation sur les 10 répétitions)
    ax.boxplot(
        resultat.importances[indices_tries].T,
        vert=False,
        tick_labels=noms_variables[indices_tries],
    )
    ax.set_title(f"Importance par permutation - {nom}")
    ax.set_xlabel("Baisse du score R² quand la variable est mélangée")
    ax.axvline(0, color="red", linestyle="--", linewidth=1)
    ax.grid(axis="x", linestyle=":", alpha=0.6)

plt.suptitle("Fiabilité réelle des critères sur le jeu de test", fontsize=14)
plt.tight_layout()
plt.show()
