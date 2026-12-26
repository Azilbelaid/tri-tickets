"""
Étape 6 : entraînement de CamemBERT pour deviner l'humeur du client
(négatif, neutre ou positif).

Même principe que pour la catégorie (07_entrainer_camembert.py), avec deux
sources de phrases :
  - des avis Amazon en français (data/humeur_fr.csv), nombreux et écrits par
    de vraies personnes, mais assez loin d'un message au service client ;
  - des messages de type ticket (data/humeur_tickets.csv), écrits pour
    ce projet : réclamations, questions neutres et remerciements.

On entraîne aussi un modèle simple (TF-IDF + régression logistique) sur les
mêmes phrases, puis on compare les deux sur deux tests jamais vus :
des avis mis de côté, et des messages de type ticket (data/test_humeur.csv).
"""

import sys
import time

import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

MODELE_DE_BASE = "modeles/camembert-base"
DOSSIER_SORTIE = "modeles/camembert_humeur"
HUMEURS = ["negatif", "neutre", "positif"]

# On n'utilise qu'une partie des avis, sinon l'entraînement prendrait des
# heures sur un PC sans carte graphique.
AVIS_TRAIN_PAR_HUMEUR = 1000
AVIS_TEST_PAR_HUMEUR = 200

# Les tickets sont peu nombreux face aux avis : on les montre 3 fois.
REPETITION_TICKETS = 3

NB_PASSAGES = 3
TAILLE_LOT = 16
VITESSE = 3e-5
MOTS_MAX = 64


def lire(fichier):
    return pd.read_csv(fichier, sep=";", encoding="utf-8-sig")


def preparer_donnees():
    avis = lire("data/humeur_fr.csv")
    test_avis = avis.groupby("humeur").sample(n=AVIS_TEST_PAR_HUMEUR, random_state=0)
    reste = avis.drop(test_avis.index)
    train_avis = reste.groupby("humeur").sample(n=AVIS_TRAIN_PAR_HUMEUR, random_state=0)
    tickets = lire("data/humeur_tickets.csv")
    train = pd.concat([train_avis] + [tickets] * REPETITION_TICKETS, ignore_index=True)
    return train, test_avis, lire("data/test_humeur.csv")


def decouper(tokeniseur, textes):
    return tokeniseur(
        list(textes), padding=True, truncation=True, max_length=MOTS_MAX, return_tensors="pt"
    )


def entrainer(tokeniseur, phrases):
    torch.manual_seed(0)
    modele = AutoModelForSequenceClassification.from_pretrained(
        MODELE_DE_BASE,
        num_labels=len(HUMEURS),
        id2label=dict(enumerate(HUMEURS)),
        label2id={nom: numero for numero, nom in enumerate(HUMEURS)},
    )
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=VITESSE, weight_decay=0.01)
    textes = phrases["texte"].tolist()
    reponses = torch.tensor([HUMEURS.index(h) for h in phrases["humeur"]])
    nb_lots = -(-len(textes) // TAILLE_LOT)
    ralentisseur = torch.optim.lr_scheduler.LinearLR(
        optimiseur, start_factor=1.0, end_factor=0.05, total_iters=NB_PASSAGES * nb_lots
    )

    modele.train()
    debut = time.time()
    for passage in range(NB_PASSAGES):
        erreur_totale = 0
        for numero, lot in enumerate(torch.randperm(len(textes)).split(TAILLE_LOT), start=1):
            entree = decouper(tokeniseur, [textes[i] for i in lot])
            erreur = modele(**entree, labels=reponses[lot]).loss
            erreur.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            optimiseur.step()
            ralentisseur.step()
            optimiseur.zero_grad()
            erreur_totale += erreur.item()
            if numero % 50 == 0 or numero == nb_lots:
                print(
                    f"  passage {passage + 1}/{NB_PASSAGES}, lot {numero}/{nb_lots} : "
                    f"erreur moyenne {erreur_totale / numero:.3f} ({time.time() - debut:.0f}s)"
                )
    return modele


def predire(modele, tokeniseur, textes):
    modele.eval()
    textes = list(textes)
    predictions = []
    with torch.no_grad():
        for i in range(0, len(textes), 32):
            scores = modele(**decouper(tokeniseur, textes[i : i + 32])).logits
            predictions += [HUMEURS[n] for n in scores.argmax(dim=1)]
    return predictions


def main():
    train, test_avis, test_tickets = preparer_donnees()
    print(f"{len(train)} phrases d'entraînement")
    tests = {"avis Amazon": test_avis, "messages de type ticket": test_tickets}

    simple = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifieur", LogisticRegression(max_iter=1000)),
    ]).fit(train["texte"], train["humeur"])

    tokeniseur = AutoTokenizer.from_pretrained(MODELE_DE_BASE)
    camembert = entrainer(tokeniseur, train)
    camembert.save_pretrained(DOSSIER_SORTIE)
    tokeniseur.save_pretrained(DOSSIER_SORTIE)
    print(f"Modèle enregistré dans {DOSSIER_SORTIE}")

    for nom, test in tests.items():
        reponses = {
            "Modèle simple": simple.predict(test["texte"]),
            "CamemBERT": predire(camembert, tokeniseur, test["texte"]),
        }
        for modele, predictions in reponses.items():
            print(f"\n{modele} sur {len(test)} {nom} :")
            print(classification_report(test["humeur"], predictions))

    print("Erreurs de CamemBERT sur les tickets :")
    for vrai, predit, texte in zip(test_tickets["humeur"], reponses["CamemBERT"], test_tickets["texte"]):
        if vrai != predit:
            print(f"[{vrai} prédit {predit}] {texte}")


if __name__ == "__main__":
    main()
