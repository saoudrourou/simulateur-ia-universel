import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000  # 1 000 biens immobiliers fictifs

villes = ["Angers", "Nantes", "Paris", "Lyon", "Bordeaux", "Rennes"]
prix_m2_ville = {
    "Angers": 3200,
    "Nantes": 3800,
    "Paris": 10500,
    "Lyon": 5100,
    "Bordeaux": 4800,
    "Rennes": 4000,
}

types_bien = ["Appartement", "Maison"]
dpe_liste = ["A", "B", "C", "D", "E", "F", "G"]
bonus_dpe = {
    "A": 1.12,
    "B": 1.07,
    "C": 1.03,
    "D": 1.00,
    "E": 0.94,
    "F": 0.87,
    "G": 0.80,
}

# Génération des variables explicatives
ville = np.random.choice(villes, size=n, p=[0.20, 0.20, 0.15, 0.15, 0.15, 0.15])
type_bien = np.random.choice(types_bien, size=n, p=[0.65, 0.35])
surface = np.where(
    type_bien == "Appartement",
    np.random.randint(20, 120, size=n),
    np.random.randint(75, 220, size=n),
)
nb_pieces = np.clip(np.round(surface / 22 + np.random.normal(0, 0.5, size=n)).astype(int), 1, 9)
annee_construction = np.random.randint(1950, 2026, size=n)
dpe = np.random.choice(dpe_liste, size=n, p=[0.06, 0.14, 0.28, 0.26, 0.14, 0.08, 0.04])
jardin_ou_balcon = np.random.choice(["Oui", "Non"], size=n, p=[0.60, 0.40])
distance_centre_km = np.round(np.random.exponential(scale=3.5, size=n) + 0.3, 1)

# Calcul d'un prix cohérent avec la réalité du marché français
base_prix = np.array([prix_m2_ville[v] for v in ville]) * surface
facteur_type = np.where(type_bien == "Maison", 1.10, 1.00)
facteur_dpe = np.array([bonus_dpe[d] for d in dpe])
facteur_ext = np.where(jardin_ou_balcon == "Oui", 1.06, 1.00)
facteur_annee = 1 + (annee_construction - 1990) * 0.0025
facteur_dist = np.exp(-0.03 * distance_centre_km)
bruit = np.random.normal(1.0, 0.05, size=n)

prix_euros = np.round(
    base_prix * facteur_type * facteur_dpe * facteur_ext * facteur_annee * facteur_dist * bruit,
    -2,
).astype(int)

df = pd.DataFrame({
    "Ville": ville,
    "Type_Bien": type_bien,
    "Surface_m2": surface,
    "Nb_Pieces": nb_pieces,
    "Annee_Construction": annee_construction,
    "Classe_DPE": dpe,
    "Exterieur_Jardin_Balcon": jardin_ou_balcon,
    "Distance_Centre_km": distance_centre_km,
    "Prix_Euros": prix_euros,
})

# Ajout volontaire de quelques cases vides pour tester le nettoyage automatique
df.loc[np.random.choice(df.index, 18, replace=False), "Annee_Construction"] = np.nan
df.loc[np.random.choice(df.index, 12, replace=False), "Classe_DPE"] = np.nan

fichier_excel = "donnees_immobilier_france.xlsx"
df.to_excel(fichier_excel, index=False, sheet_name="Biens_Immobiliers")
print(f"Fichier '{fichier_excel}' créé avec succès ({len(df)} lignes) !")
