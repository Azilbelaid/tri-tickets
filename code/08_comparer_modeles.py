"""
Étape 5bis : comparaison du modèle simple et de CamemBERT.

Les deux modèles ont été entraînés sur les mêmes phrases. On les évalue ici
sur les mêmes messages, qu'aucun des deux n'a vus.

Par défaut, le test est data/test_realiste.csv. On peut en donner un autre :
  python code/08_comparer_modeles.py data/test_avis_reels.csv
"""

import sys
import time

import joblib
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, recall_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")

FICHIER_TEST = sys.argv[1] if len(sys.argv) > 1 else "data/test_realiste.csv"
MODELE_SIMPLE = "modeles/modele_simple_enrichi.joblib"
CAMEMBERT = "modeles/camembert_categorie"


def main():
    test = pd.read_csv(FICHIER_TEST, sep=";", encoding="utf-8-sig")

    simple = joblib.load(MODELE_SIMPLE)
    test["simple"] = simple.predict(test["texte"])

    tokeniseur = AutoTokenizer.from_pretrained(CAMEMBERT)
    camembert = AutoModelForSequenceClassification.from_pretrained(CAMEMBERT)
    camembert.eval()

    # Un message à la fois, comme dans la future démo, pour mesurer le temps.
    predictions = []
    debut = time.time()
    with torch.no_grad():
        for texte in test["texte"]:
            entree = tokeniseur(texte, truncation=True, max_length=64, return_tensors="pt")
            numero = camembert(**entree).logits.argmax().item()
            predictions.append(camembert.config.id2label[numero])
    duree = (time.time() - debut) / len(test)
    test["camembert"] = predictions

    categories = sorted(test["categorie"].unique())
    tableau = pd.DataFrame(index=categories + ["TOTAL"])
    for nom in ["simple", "camembert"]:
        rappels = recall_score(test["categorie"], test[nom], labels=categories, average=None)
        total = accuracy_score(test["categorie"], test[nom])
        tableau[nom] = [f"{valeur:.0%}" for valeur in [*rappels, total]]
    print("Part des messages bien classés :\n")
    print(tableau)
    print(f"\nTemps de CamemBERT : {duree:.2f} s par message")

    erreurs = test[test["categorie"] != test["camembert"]]
    print(f"\n{len(erreurs)} erreurs de CamemBERT :\n")
    for _, ligne in erreurs.iterrows():
        print(f"[{ligne['categorie']} prédit {ligne['camembert']}] {ligne['texte']}")


if __name__ == "__main__":
    main()
