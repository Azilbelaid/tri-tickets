"""
Étape 5 : entraînement de CamemBERT pour deviner la catégorie d'un message.

CamemBERT est un modèle de langage qui a déjà lu énormément de texte
français. On ne part donc pas de zéro : on lui montre nos phrases pour qu'il
s'adapte à notre tâche. C'est ce qu'on appelle le "fine-tuning".

On utilise exactement les mêmes phrases que pour le modèle simple enrichi
(06_modele_simple_enrichi.py), pour que la comparaison soit juste.

Deux façons de le lancer :
  python code/07_entrainer_camembert.py
      entraîne le modèle final et l'enregistre
  python code/07_entrainer_camembert.py validation
      estime le score par validation croisée (5 entraînements, donc plus long)
"""

import sys
import time

import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

MODELE_DE_BASE = "modeles/camembert-base"
DOSSIER_SORTIE = "modeles/camembert_categorie"
FICHIER_ENRICHI = "data/phrases_enrichies.csv"
FICHIER_BITEXT = "data/tickets_categorie_fr.csv"
BITEXT_PAR_CATEGORIE = 20

CATEGORIES = ["autre", "facture", "reclamation", "resiliation", "technique"]

NB_PASSAGES = 8  # nombre de fois où le modèle revoit toutes les phrases
TAILLE_LOT = 16  # nombre de phrases vues avant chaque correction
VITESSE = 5e-5  # force de chaque correction (le "learning rate")
MOTS_MAX = 64  # longueur maximale d'un message, en morceaux de mots


def charger_phrases():
    """Les mêmes phrases que pour le modèle simple enrichi."""
    enrichies = pd.read_csv(FICHIER_ENRICHI, sep=";", encoding="utf-8-sig")
    bitext = pd.read_csv(FICHIER_BITEXT, sep=";", encoding="utf-8-sig")
    bitext = bitext.rename(columns={"texte_fr": "texte"})
    bitext = bitext.groupby("categorie").sample(n=BITEXT_PAR_CATEGORIE, random_state=0)
    return enrichies, bitext


def preparer(tokeniseur, textes):
    """Découpe les textes en morceaux de mots, puis en nombres."""
    return tokeniseur(
        list(textes), padding=True, truncation=True, max_length=MOTS_MAX, return_tensors="pt"
    )


def entrainer(tokeniseur, phrases):
    torch.manual_seed(0)  # pour obtenir le même résultat à chaque lancement
    modele = AutoModelForSequenceClassification.from_pretrained(
        MODELE_DE_BASE,
        num_labels=len(CATEGORIES),
        id2label=dict(enumerate(CATEGORIES)),
        label2id={nom: numero for numero, nom in enumerate(CATEGORIES)},
    )
    optimiseur = torch.optim.AdamW(modele.parameters(), lr=VITESSE, weight_decay=0.01)

    textes = phrases["texte"].tolist()
    reponses = torch.tensor([CATEGORIES.index(c) for c in phrases["categorie"]])
    nb_lots = -(-len(textes) // TAILLE_LOT)

    # La vitesse diminue petit à petit : grandes corrections au début,
    # petits réglages à la fin.
    ralentisseur = torch.optim.lr_scheduler.LinearLR(
        optimiseur, start_factor=1.0, end_factor=0.05, total_iters=NB_PASSAGES * nb_lots
    )

    modele.train()
    for passage in range(NB_PASSAGES):
        debut = time.time()
        erreur_totale = 0
        for lot in torch.randperm(len(textes)).split(TAILLE_LOT):
            entree = preparer(tokeniseur, [textes[i] for i in lot])
            erreur = modele(**entree, labels=reponses[lot]).loss
            erreur.backward()  # calcule comment corriger le modèle
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            optimiseur.step()  # applique la correction
            ralentisseur.step()
            optimiseur.zero_grad()
            erreur_totale += erreur.item()
        print(
            f"  passage {passage + 1}/{NB_PASSAGES} : "
            f"erreur {erreur_totale / nb_lots:.3f} ({time.time() - debut:.0f}s)"
        )
    return modele


def predire(modele, tokeniseur, textes):
    modele.eval()
    with torch.no_grad():
        scores = modele(**preparer(tokeniseur, textes)).logits
    return [CATEGORIES[i] for i in scores.argmax(dim=1)]


def validation_croisee(tokeniseur, enrichies, bitext):
    """Même découpage en 5 parts que pour le modèle simple enrichi."""
    scores = []
    decoupage = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for index_train, index_test in decoupage.split(enrichies, enrichies["categorie"]):
        test = enrichies.iloc[index_test]
        modele = entrainer(tokeniseur, pd.concat([enrichies.iloc[index_train], bitext]))
        score = (predire(modele, tokeniseur, test["texte"]) == test["categorie"]).mean()
        scores.append(score)
        print(f"Part {len(scores)}/5 : {score:.0%}")
    print(f"Score moyen en validation croisée : {sum(scores) / len(scores):.0%}")


def main():
    tokeniseur = AutoTokenizer.from_pretrained(MODELE_DE_BASE)
    enrichies, bitext = charger_phrases()

    if "validation" in sys.argv:
        validation_croisee(tokeniseur, enrichies, bitext)
        return

    phrases = pd.concat([enrichies, bitext])
    print(f"Entraînement sur {len(phrases)} phrases")
    modele = entrainer(tokeniseur, phrases)
    modele.save_pretrained(DOSSIER_SORTIE)
    tokeniseur.save_pretrained(DOSSIER_SORTIE)
    print(f"Modèle enregistré dans {DOSSIER_SORTIE}")


if __name__ == "__main__":
    main()
