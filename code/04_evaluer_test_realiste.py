"""
Étape 3bis : évaluation sur un test réaliste.

Contrairement à data/tickets_categorie_fr.csv (traduit d'un jeu de données
artificiel), data/test_realiste.csv contient 125 messages écrits pour ce
projet, jamais vus par aucun modèle, dans plusieurs secteurs (télécom, banque,
assurance). C'est ce test-là qui compte vraiment pour juger si un modèle
généralise bien, pas le score (quasi parfait) sur les phrases Bitext.

Ce script évalue un modèle déjà entraîné sur ce test réaliste. On peut choisir
le modèle en donnant son fichier, par exemple :
  python code/04_evaluer_test_realiste.py modeles/modele_simple_enrichi.joblib
"""

import sys

import joblib
import pandas as pd
from sklearn.metrics import classification_report

FICHIER_TEST = "data/test_realiste.csv"
FICHIER_MODELE = sys.argv[1] if len(sys.argv) > 1 else "modeles/modele_simple.joblib"


def main():
    test = pd.read_csv(FICHIER_TEST, sep=";", encoding="utf-8-sig")
    print(f"{len(test)} messages de test réaliste chargés")

    modele = joblib.load(FICHIER_MODELE)

    predictions = modele.predict(test["texte"])

    print("\nRésultats sur le test réaliste (jamais vu par le modèle) :\n")
    print(classification_report(test["categorie"], predictions))

    # On affiche aussi les erreurs une par une, pour comprendre ce qui coince.
    erreurs = test.assign(prediction=predictions)
    erreurs = erreurs[erreurs["categorie"] != erreurs["prediction"]]
    if len(erreurs) > 0:
        print(f"\n{len(erreurs)} erreurs :\n")
        for _, ligne in erreurs.iterrows():
            print(f"[{ligne['categorie']} prédit {ligne['prediction']}] {ligne['texte']}")
    else:
        print("\nAucune erreur.")


if __name__ == "__main__":
    main()
