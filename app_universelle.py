import io
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

st.set_page_config(page_title="AutoML & Simulateur", page_icon="🚀", layout="wide")
st.title("🚀 Entraîneur, Simulateur & Prédiction par Lot")

# --- FONCTION DE LECTURE UNIVERSELLE ---
def lire_fichier(fichier_uploade):
    if fichier_uploade.name.endswith(".csv"):
        return pd.read_csv(fichier_uploade, sep=None, engine="python")
    return pd.read_excel(fichier_uploade)

# --- ÉTAPE 1 : CHARGEMENT DU FICHIER D'ENTRAÎNEMENT ---
st.sidebar.header("1. Données d'entraînement")
fichier = st.sidebar.file_uploader(
    "Importez le fichier historique (CSV/Excel)", type=["csv", "xlsx", "xls"], key="train_file"
)

if fichier is None:
    st.info(
        "👈 Commencez par importer votre fichier d'entraînement **CSV** ou **Excel** dans le menu à gauche.\n\n"
        "Une fois le modèle entraîné, vous aurez accès au **simulateur unitaire** et à la **prédiction par lot**."
    )
    st.stop()

df = lire_fichier(fichier)

with st.expander("👀 Aperçu des données d'entraînement", expanded=False):
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"Dimensions : {df.shape[0]} lignes × {df.shape[1]} colonnes")

# --- ÉTAPE 2 : CONFIGURATION DU MODÈLE ---
st.sidebar.header("2. Configuration")
colonnes_numeriques_cibles = df.select_dtypes(include=[np.number]).columns.tolist()

if not colonnes_numeriques_cibles:
    st.error("Aucune colonne numérique trouvée pour servir de cible à prédire.")
    st.stop()

cible = st.sidebar.selectbox(
    "🎯 Colonne à prédire (Cible)",
    colonnes_numeriques_cibles,
    index=len(colonnes_numeriques_cibles) - 1,
)

toutes_features = [c for c in df.columns if c != cible]
features_choisies = st.sidebar.multiselect(
    "📊 Variables explicatives à utiliser",
    toutes_features,
    default=toutes_features,
)

if not features_choisies:
    st.warning("Sélectionnez au moins une variable explicative.")
    st.stop()

# --- ÉTAPE 3 : ENTRAÎNEMENT DU PIPELINE ---
@st.cache_resource(show_spinner="Entraînement du modèle XGBoost en cours...")
def entrainer_modele(donnees, cols_x, col_y):
    df_clean = donnees.dropna(subset=[col_y]).copy()
    X = df_clean[cols_x]
    y = df_clean[col_y]

    cols_num = X.select_dtypes(include=[np.number]).columns.tolist()
    cols_cat = [c for c in cols_x if c not in cols_num]

    preprocesseur = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), cols_num),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
                ]),
                cols_cat,
            ),
        ]
    )

    pipeline = Pipeline([
        ("prep", preprocesseur),
        ("model", XGBRegressor(n_estimators=150, learning_rate=0.08, max_depth=6, random_state=42)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    r2 = r2_score(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5

    joblib.dump(pipeline, "modele_personnalise.joblib", compress=3)
    return pipeline, r2, rmse, cols_num, cols_cat, X

pipeline, r2, rmse, cols_num, cols_cat, X_ref = entrainer_modele(df, features_choisies, cible)

# Affichage des performances globales
m1, m2, m3 = st.columns(3)
m1.metric("Score de précision (R²)", f"{r2:.3f}")
m2.metric("Erreur moyenne (RMSE)", f"{rmse:,.2f}")
m3.metric("Variables actives", f"{len(features_choisies)} colonnes")

st.divider()

# --- ONGLETS DE L'APPLICATION ---
onglet_simu, onglet_batch = st.tabs([
    "🎛️ Simulateur unitaire & Explication",
    "📂 Prédiction par lot (Fichier Excel/CSV)",
])

# =====================================================================
# ONGLET 1 : SIMULATEUR UNITAIRE
# =====================================================================
with onglet_simu:
    st.subheader(f"Estimer une ligne manuellement ({cible})")

    valeurs_utilisateur = {}
    grille = st.columns(3)

    for i, col in enumerate(features_choisies):
        bloc = grille[i % 3]
        if col in cols_num:
            v_min = float(X_ref[col].min())
            v_max = float(X_ref[col].max())
            v_med = float(X_ref[col].median())
            if v_min == v_max:
                v_max = v_min + 1.0
            valeurs_utilisateur[col] = bloc.slider(
                f"{col}", min_value=v_min, max_value=v_max, value=v_med
            )
        else:
            options = sorted(X_ref[col].dropna().astype(str).unique().tolist())
            valeurs_utilisateur[col] = bloc.selectbox(f"{col}", options)

    df_saisie = pd.DataFrame([valeurs_utilisateur])
    prediction = pipeline.predict(df_saisie)[0]

    st.divider()
    st.metric(label=f"🎯 Valeur prédite ({cible})", value=f"{prediction:,.2f}")

    # Graphique SHAP
    st.subheader("🔍 Pourquoi cette prédiction ? (Impact de chaque variable)")
    X_transforme = pipeline.named_steps["prep"].transform(df_saisie)
    ordre_colonnes_transformees = cols_num + cols_cat

    dmatrix = xgb.DMatrix(X_transforme)
    contribs = pipeline.named_steps["model"].get_booster().predict(dmatrix, pred_contribs=True)[0]

    impacts = contribs[:-1]
    valeur_base = contribs[-1]

    st.caption(f"Valeur moyenne de départ : **{valeur_base:,.2f}** + ajustements = **{prediction:,.2f}**")

    indices = np.argsort(np.abs(impacts))
    impacts_tries = impacts[indices]
    noms_tries = np.array(ordre_colonnes_transformees)[indices]
    couleurs = ["#2ca02c" if v >= 0 else "#d62728" for v in impacts_tries]

    fig, ax = plt.subplots(figsize=(9, max(3.5, len(noms_tries) * 0.45)))
    barres = ax.barh(noms_tries, impacts_tries, color=couleurs)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel(f"Impact sur {cible}")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    marge = max(np.abs(impacts_tries)) * 0.2 if max(np.abs(impacts_tries)) > 0 else 1.0
    ax.set_xlim(min(impacts_tries) - marge, max(impacts_tries) + marge)

    for barre, val in zip(barres, impacts_tries):
        align = "left" if val >= 0 else "right"
        offset = marge * 0.06 if val >= 0 else -marge * 0.06
        ax.text(
            val + offset,
            barre.get_y() + barre.get_height() / 2,
            f"{val:+,.2f}",
            va="center",
            ha=align,
            fontsize=9,
            fontweight="bold",
            color="#1b6b1b" if val >= 0 else "#a61c1c",
        )

    plt.tight_layout()
    st.pyplot(fig)

# =====================================================================
# ONGLET 2 : PRÉDICTION PAR LOT (BATCH)
# =====================================================================
with onglet_batch:
    st.subheader("Calculer les prédictions sur tout un fichier d'un seul coup")
    st.write(
        f"Importez un fichier contenant vos nouvelles lignes à estimer (avec les colonnes : "
        f"`{', '.join(features_choisies)}`)."
    )

    # Bouton pratique pour télécharger un modèle vierge à remplir
    modele_vierge = X_ref.head(15).copy()
    buffer_vierge = io.BytesIO()
    with pd.ExcelWriter(buffer_vierge, engine="openpyxl") as writer:
        modele_vierge.to_excel(writer, index=False, sheet_name="A_Predire")

    st.download_button(
        label="📥 Télécharger un fichier Excel modèle à tester (15 lignes sans prix)",
        data=buffer_vierge.getvalue(),
        file_name="modele_vierge_a_predire.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    st.divider()

    fichier_batch = st.file_uploader(
        "📤 Importez le fichier à compléter (CSV ou Excel)",
        type=["csv", "xlsx", "xls"],
        key="batch_file",
    )

    if fichier_batch is not None:
        df_nouveau = lire_fichier(fichier_batch)

        # Vérification des colonnes requises
        colonnes_manquantes = [c for c in features_choisies if c not in df_nouveau.columns]

        if colonnes_manquantes:
            st.error(
                f"❌ Il manque les colonnes suivantes dans votre fichier : **{', '.join(colonnes_manquantes)}**"
            )
        else:
            # Prédiction sur toutes les lignes
            predictions_lot = pipeline.predict(df_nouveau[features_choisies])
            df_resultat = df_nouveau.copy()
            colonne_pred = f"{cible}_Predite"
            df_resultat[colonne_pred] = np.round(predictions_lot, 2)

            st.success(f"✅ **{len(df_resultat)} lignes** estimées avec succès !")
            st.dataframe(df_resultat, use_container_width=True)

            # Export en mémoire vers un fichier Excel téléchargeable
            buffer_sortie = io.BytesIO()
            with pd.ExcelWriter(buffer_sortie, engine="openpyxl") as writer:
                df_resultat.to_excel(writer, index=False, sheet_name="Predictions")

            st.download_button(
                label="💾 Télécharger le fichier Excel complété (.xlsx)",
                data=buffer_sortie.getvalue(),
                file_name=f"predictions_{fichier_batch.name.rsplit('.', 1)[0]}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
            )
