"""
Étape 3ter : le même modèle simple, entraîné sur des phrases plus variées.

Le premier modèle (03_modele_simple.py) échoue sur des messages réalistes,
car les phrases Bitext se ressemblent trop. Ici, on l'entraîne surtout sur
data/phrases_enrichies.csv : 430 phrases variées, écrites pour ce projet.

Ce qu'il fait, dans l'ordre :
  1. Charge les phrases enrichies et quelques phrases Bitext par catégorie.
  2. Estime le score par validation croisée : on découpe les phrases
     enrichies en 5 parts, et chaque part sert de test à tour de rôle.
  3. Entraîne le modèle final sur toutes les phrases et l'enregistre.
"""

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

FICHIER_ENRICHI = "data/phrases_enrichies.csv"
FICHIER_BITEXT = "data/tickets_categorie_fr.csv"
FICHIER_MODELE = "modeles/modele_simple_enrichi.joblib"

# Au-delà d'une vingtaine de phrases Bitext par catégorie, le score en
# validation croisée baisse : elles noient les phrases variées.
BITEXT_PAR_CATEGORIE = 20


def creer_modele():
    return Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifieur", LogisticRegression(max_iter=1000)),
    ])


def main():
    enrichies = pd.read_csv(FICHIER_ENRICHI, sep=";", encoding="utf-8-sig")
    bitext = pd.read_csv(FICHIER_BITEXT, sep=";", encoding="utf-8-sig")
    bitext = bitext.rename(columns={"texte_fr": "texte"})
    bitext = bitext.groupby("categorie").sample(n=BITEXT_PAR_CATEGORIE, random_state=0)
    print(f"{len(enrichies)} phrases enrichies + {len(bitext)} phrases Bitext")

    # Les phrases Bitext restent toujours dans l'entraînement : on veut
    # mesurer le score uniquement sur des phrases variées.
    scores = []
    decoupage = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for index_train, index_test in decoupage.split(enrichies, enrichies["categorie"]):
        train = pd.concat([enrichies.iloc[index_train], bitext])
        test = enrichies.iloc[index_test]
        modele = creer_modele().fit(train["texte"], train["categorie"])
        scores.append(modele.score(test["texte"], test["categorie"]))
    print(f"Score moyen en validation croisée : {sum(scores) / len(scores):.0%}")

    tout = pd.concat([enrichies, bitext])
    modele = creer_modele().fit(tout["texte"], tout["categorie"])
    joblib.dump(modele, FICHIER_MODELE)
    print(f"Modèle enregistré dans {FICHIER_MODELE}")


if __name__ == "__main__":
    main()
