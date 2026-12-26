"""
Étape 7 : calcul de tout ce qu'il faut pour les graphiques.

  1. Les scores des deux modèles, pour la catégorie et l'humeur, sur chaque
     jeu de test.
  2. Le poids de chaque mot pour chaque catégorie, dans les deux modèles :
     - modèle simple : le poids se lit directement dans la régression ;
     - CamemBERT : il n'a pas de poids par mot. On retire donc le mot de
       chaque phrase où il apparaît, et on regarde de combien le score de
       chaque catégorie baisse. S'il baisse beaucoup, le mot comptait.

Le résultat est enregistré dans images/donnees_graphiques.json.
"""

import importlib
import json
import os
import re
import sys
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

FICHIER_SORTIE = "images/donnees_graphiques.json"
SIMPLE = "modeles/modele_simple_enrichi"
CAMEMBERT = "modeles/camembert_categorie"
CATEGORIES = ["autre", "facture", "reclamation", "resiliation", "technique"]

# Un mot vu dans moins de 4 phrases donnerait un poids trop dû au hasard.
PHRASES_MIN_PAR_MOT = 4

TESTS_CATEGORIE = {
    "realiste": "data/test_realiste.csv",
    "avis1": "data/test_avis_reels.csv",
    "avis2": "data/test_avis_reels_2.csv",
}
TESTS_HUMEUR = {
    "tickets": "data/test_humeur.csv",
    "avis1": "data/test_avis_reels.csv",
    "avis2": "data/test_avis_reels_2.csv",
}


def lire(fichier):
    return pd.read_csv(fichier, sep=";", encoding="utf-8-sig")


class Camembert:
    def __init__(self, dossier):
        self.tokeniseur = AutoTokenizer.from_pretrained(dossier)
        self.modele = AutoModelForSequenceClassification.from_pretrained(dossier).eval()
        self.noms = [self.modele.config.id2label[i] for i in range(self.modele.config.num_labels)]

    def scores(self, textes):
        """Un score par classe pour chaque texte (avant passage en %)."""
        textes = list(textes)
        # Des textes de longueur proche dans chaque lot : moins de calcul inutile.
        ordre = sorted(range(len(textes)), key=lambda i: len(textes[i]))
        resultat = np.zeros((len(textes), len(self.noms)))
        with torch.no_grad():
            for i in range(0, len(ordre), 32):
                lot = ordre[i : i + 32]
                entree = self.tokeniseur([textes[j] for j in lot], padding=True, truncation=True,
                                         max_length=64, return_tensors="pt")
                resultat[lot] = self.modele(**entree).logits.numpy()
        return resultat

    def predict(self, textes):
        return np.array([self.noms[i] for i in self.scores(textes).argmax(axis=1)])


def evaluer(modele, test, colonne):
    """Nombre de bonnes réponses, au total et par classe."""
    predictions = modele.predict(test["texte"])
    juste = pd.Series(predictions == test[colonne].to_numpy(), index=test.index)
    detail = juste.groupby(test[colonne]).agg(["sum", "count"])
    return {
        "bons": int(juste.sum()),
        "total": len(test),
        "detail": {c: [int(l["sum"]), int(l["count"])] for c, l in detail.iterrows()},
        "erreurs": [
            [int(i) + 1, vrai, predit]
            for i, vrai, predit, ok in zip(test.index, test[colonne], predictions, juste) if not ok
        ],
    }


def poids_camembert(camembert, phrases, mots):
    decouper = TfidfVectorizer().build_analyzer()
    originales = camembert.scores(phrases)
    versions, origine, mot_retire = [], [], []
    for numero, phrase in enumerate(phrases):
        for mot in set(decouper(phrase)) & mots:
            versions.append(re.sub(rf"\b{re.escape(mot)}\b", "", phrase, flags=re.IGNORECASE))
            origine.append(numero)
            mot_retire.append(mot)
    print(f"{len(versions)} phrases à analyser, avec un mot en moins")
    baisses = originales[origine] - camembert.scores(versions)
    par_mot = defaultdict(list)
    for mot, baisse in zip(mot_retire, baisses):
        par_mot[mot].append(baisse)
    ordre = [camembert.noms.index(c) for c in CATEGORIES]
    return {mot: np.mean(b, axis=0)[ordre] for mot, b in par_mot.items()}


def main():
    simple = joblib.load(f"{SIMPLE}.joblib")
    camembert = Camembert(CAMEMBERT)
    resultat = {"categorie": {}, "humeur": {}}

    modeles = {"simple": simple, "camembert": camembert}
    if os.path.exists(f"{CAMEMBERT}_v1"):  # la version d'avant la correction
        modeles["simple_v1"] = joblib.load(f"{SIMPLE}_v1.joblib")
        modeles["camembert_v1"] = Camembert(f"{CAMEMBERT}_v1")
    for nom, fichier in TESTS_CATEGORIE.items():
        resultat["categorie"][nom] = {m: evaluer(o, lire(fichier), "categorie") for m, o in modeles.items()}

    # Le modèle simple d'humeur s'entraîne en quelques secondes.
    train, _, _ = importlib.import_module("10_entrainer_humeur").preparer_donnees()
    simple_humeur = make_pipeline(TfidfVectorizer(), LogisticRegression(max_iter=1000))
    simple_humeur.fit(train["texte"], train["humeur"])
    modeles = {"simple": simple_humeur, "camembert": Camembert("modeles/camembert_humeur")}
    for nom, fichier in TESTS_HUMEUR.items():
        resultat["humeur"][nom] = {m: evaluer(o, lire(fichier), "humeur") for m, o in modeles.items()}
    print("Scores calculés")

    # Poids des mots, mesurés sur les phrases d'entraînement.
    enrichies, bitext = importlib.import_module("07_entrainer_camembert").charger_phrases()
    phrases = pd.concat([enrichies["texte"], bitext["texte"]]).tolist()
    decouper = TfidfVectorizer().build_analyzer()
    frequence = pd.Series([m for p in phrases for m in set(decouper(p))]).value_counts()
    mots = {m for m in frequence[frequence >= PHRASES_MIN_PAR_MOT].index if not m.isdigit()}

    vocabulaire = simple["tfidf"].vocabulary_
    coefficients = simple["classifieur"].coef_
    ordre = [list(simple["classifieur"].classes_).index(c) for c in CATEGORIES]
    poids = poids_camembert(camembert, phrases, mots)
    resultat["categories"] = CATEGORIES
    resultat["mots"] = [
        {
            "mot": mot,
            "phrases": int(frequence[mot]),
            "simple": [round(float(x), 3) for x in coefficients[ordre, vocabulaire[mot]]],
            "camembert": [round(float(x), 3) for x in poids[mot] - poids[mot].mean()],
        }
        for mot in sorted(mots)
    ]
    with open(FICHIER_SORTIE, "w", encoding="utf-8") as f:
        json.dump(resultat, f, ensure_ascii=False)
    print(f"{len(mots)} mots, enregistré dans {FICHIER_SORTIE}")


if __name__ == "__main__":
    main()
