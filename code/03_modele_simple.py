"""
Étape 3 : modèle simple de référence (TF-IDF + régression logistique).

Ce script part de data/tickets_categorie_fr.csv (les phrases françaises avec
leur catégorie) et entraîne un premier modèle, simple et rapide, qui sert de
référence : si un modèle plus gros comme CamemBERT ne fait pas mieux que ça,
ça ne vaut pas le coup de l'utiliser.

Ce qu'il fait, dans l'ordre :
  1. Charge les phrases et sépare 80 % entraînement / 20 % test.
  2. Transforme les phrases en nombres avec TF-IDF.
  3. Entraîne une régression logistique sur l'entraînement.
  4. Évalue sur le test : score global, puis score par catégorie (important,
     car "reclamation" n'a que 132 phrases au total).
  5. Enregistre le modèle entraîné pour pouvoir le réutiliser dans la démo
     sans avoir à le ré-entraîner.
"""

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

FICHIER_DONNEES = "data/tickets_categorie_fr.csv"
FICHIER_MODELE = "modeles/modele_simple.joblib"


def main():
    donnees = pd.read_csv(FICHIER_DONNEES, sep=";", encoding="utf-8-sig")
    print(f"{len(donnees)} phrases chargées")

    # On sépare 80 % pour l'entraînement, 20 % pour le test. stratify= garde
    # la même proportion de chaque catégorie des deux côtés (sinon le tirage
    # au hasard pourrait, par exemple, mettre trop peu de "reclamation" dans
    # le test). random_state=0 pour que le découpage soit toujours le même.
    X_train, X_test, y_train, y_test = train_test_split(
        donnees["texte_fr"],
        donnees["categorie"],
        test_size=0.2,
        stratify=donnees["categorie"],
        random_state=0,
    )
    print(f"{len(X_train)} phrases d'entraînement, {len(X_test)} phrases de test")

    # Un pipeline enchaîne deux étapes : d'abord TF-IDF transforme le texte
    # en nombres, puis la régression logistique apprend à partir de ces
    # nombres. En les mettant ensemble, on est sûr d'appliquer exactement
    # la même transformation au test et, plus tard, à la démo.
    modele = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifieur", LogisticRegression(max_iter=1000)),
    ])

    modele.fit(X_train, y_train)

    predictions = modele.predict(X_test)

    print("\nRésultats sur les phrases de test (jamais vues à l'entraînement) :\n")
    print(classification_report(y_test, predictions))

    joblib.dump(modele, FICHIER_MODELE)
    print(f"Modèle enregistré dans {FICHIER_MODELE}")


if __name__ == "__main__":
    main()
