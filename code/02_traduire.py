"""
Étape 2 : traduction en français des phrases nettoyées.

Ce script part de data/a_traduire.csv (produit par 01_nettoyer_donnees.py)
et produit data/tickets_categorie_fr.csv, avec une colonne de plus :
la traduction française de chaque phrase.

Le traducteur utilisé est opus-mt-tc-big-en-fr (Helsinki-NLP), un modèle
gratuit qui tourne entièrement sur cet ordinateur, sans connexion ni coût,
une fois téléchargé dans modeles/opus-mt-tc-big-en-fr.

Le script traduit par lots (plus rapide qu'une phrase à la fois), et
reprend automatiquement là où il s'était arrêté si on le relance : utile
car la traduction de tout le corpus prend un certain temps sur un PC.
"""

import csv
import os
import sys
import time

import torch
from transformers import MarianMTModel, MarianTokenizer

sys.stdout.reconfigure(encoding="utf-8")

MODELE = "modeles/opus-mt-tc-big-en-fr"
FICHIER_SOURCE = "data/a_traduire.csv"
FICHIER_SORTIE = "data/tickets_categorie_fr.csv"
TAILLE_LOT = 32  # nombre de phrases traduites en même temps

# Le modèle choisit, à chaque mot, parmi plusieurs possibilités : avec
# num_beams=1 il garde juste la plus probable (plus rapide), avec un
# nombre plus grand il explore plusieurs pistes avant de choisir
# (un peu plus lent, pas forcément meilleur pour des phrases aussi courtes).
NUM_BEAMS = 1


def deja_traduites() -> set:
    """Les phrases déjà traduites lors d'un lancement précédent, pour ne
    pas les refaire si le script est relancé."""
    if not os.path.exists(FICHIER_SORTIE):
        return set()
    with open(FICHIER_SORTIE, encoding="utf-8-sig") as f:
        return {r["texte_en"] for r in csv.DictReader(f, delimiter=";")}


def main():
    torch.set_num_threads(os.cpu_count() or 4)

    with open(FICHIER_SOURCE, encoding="utf-8-sig") as f:
        phrases = list(csv.DictReader(f, delimiter=";"))

    deja = deja_traduites()
    restantes = [r for r in phrases if r["texte_en"] not in deja]
    print(f"{len(phrases)} phrases au total, {len(restantes)} à traduire")

    if not restantes:
        print("Rien à faire : tout est déjà traduit.")
        return

    tokeniseur = MarianTokenizer.from_pretrained(MODELE)
    modele = MarianMTModel.from_pretrained(MODELE)

    nouveau_fichier = not deja
    fichier = open(FICHIER_SORTIE, "a" if deja else "w", encoding="utf-8-sig", newline="")
    ecrivain = csv.writer(fichier, delimiter=";")
    if nouveau_fichier:
        ecrivain.writerow(["intent", "categorie", "texte_en", "texte_fr"])

    debut = time.time()
    for i in range(0, len(restantes), TAILLE_LOT):
        lot = restantes[i : i + TAILLE_LOT]
        entree = tokeniseur([r["texte_en"] for r in lot], return_tensors="pt", padding=True)
        sortie = modele.generate(**entree, max_new_tokens=60, num_beams=NUM_BEAMS)
        traductions = tokeniseur.batch_decode(sortie, skip_special_tokens=True)

        for ligne, traduction in zip(lot, traductions):
            ecrivain.writerow([ligne["intent"], ligne["categorie"], ligne["texte_en"], traduction])
        fichier.flush()  # on sauvegarde au fur et à mesure, pas seulement à la fin

        fait = i + len(lot)
        ecoule = time.time() - debut
        restant_estime = ecoule / fait * (len(restantes) - fait)
        print(f"{fait}/{len(restantes)} ({ecoule:.0f}s écoulées, ~{restant_estime:.0f}s restantes)")

    fichier.close()
    print("Terminé.")


if __name__ == "__main__":
    main()
