"""
Étape 1 : nettoyage des données brutes (Bitext télécom, en anglais).

Ce script part du fichier brut téléchargé (data/brut/bitext_telecom_en.csv)
et produit un fichier propre, prêt à être traduit en français
(data/a_traduire.csv).

Ce qu'il fait, dans l'ordre :
  1. Retire les phrases marquées comme abîmées (fautes de frappe, gros mots).
  2. Retire les doublons (même phrase écrite deux fois).
  3. Range chaque phrase dans une des 5 catégories du projet.
  4. Réduit la catégorie "autre", trop grande, pour rééquilibrer le jeu
     de données (sinon un modèle pourrait répondre "autre" tout le temps
     et sembler bon sans vraiment apprendre).
  5. Corrige des pièges de traduction : certains mots anglais se feraient
     mal traduire par opus-mt-tc-big-en-fr (ex. "appeal" en "appeler" au
     lieu de "contester", "bill" en "projet de loi" au lieu de "facture").
"""

import re
import random

import pandas as pd

FICHIER_BRUT = "data/brut/bitext_telecom_en.csv"
FICHIER_SORTIE = "data/a_traduire.csv"

# Combien de phrases on garde au maximum dans la catégorie "autre",
# pour ne pas qu'elle écrase les autres catégories, plus rares.
MAX_PHRASES_AUTRE = 600

# Correspondance entre les "intentions" très précises du jeu de données
# et les 5 catégories de notre projet. Tout ce qui n'est pas dans cette
# liste tombe dans "autre".
CATEGORIE_PAR_INTENTION = {
    "dispute_invoice": "facture",
    "invoices": "facture",
    "get_compensation": "reclamation",
    "report_problem": "technique",
    "report_poor_signal_coverage": "technique",
    "cancel_plan": "resiliation",
    "check_cancellation_fee": "resiliation",
    "change_provider": "resiliation",
}

# Lettres qui marquent une phrase "abîmée" dans la colonne "tags" du jeu de
# données d'origine (légende officielle de Bitext) :
#   Z = fautes de frappe ("chek" au lieu de "check")
#   Q = langage familier/texto ("can u tell me...")
#   W = ton vif/frustré de client mécontent (pas forcément un gros mot)
# On les retire toutes les trois : ce ne sont pas des phrases "bien écrites"
# dont on veut que le modèle apprenne le style.
TAGS_PHRASES_ABIMEES = set("ZQW")


def categorie(intention: str) -> str:
    """Donne la catégorie du projet pour une intention du jeu de données."""
    return CATEGORIE_PAR_INTENTION.get(intention, "autre")


def corriger_pieges_traduction(texte: str) -> str:
    """Remplace, avant traduction, les mots anglais que le traducteur rend
    mal, par un synonyme déjà présent ailleurs dans le jeu de données (et
    bien traduit, lui) :
      - "appeal"/"appealing" (= contester) traduit à tort par "appeler"
      - "bill" tout seul (= facture) traduit à tort par "projet de loi"
        (mais "phone bill"/"internet bill" sont, eux, bien traduits)
      - "challenge" (= contester) traduit à tort par "défier"
    """
    texte = re.sub(r"\bappealing\b", "disputing", texte, flags=re.IGNORECASE)
    texte = re.sub(r"\bappeal\b", "dispute", texte, flags=re.IGNORECASE)
    texte = re.sub(r"(?<!phone )(?<!internet )\ba bill\b", "an invoice", texte, flags=re.IGNORECASE)
    texte = re.sub(r"(?<!phone )(?<!internet )\bbill\b", "invoice", texte, flags=re.IGNORECASE)
    texte = re.sub(r"\bchallenge\b", "dispute", texte, flags=re.IGNORECASE)
    return texte


def cle_doublon(texte: str) -> str:
    """Transforme une phrase en une forme simplifiée, pour repérer les
    doublons même s'ils ont une ponctuation ou des espaces différents."""
    return re.sub(r"\W+", " ", texte.lower()).strip()


def main():
    donnees = pd.read_csv(FICHIER_BRUT, encoding="utf-8-sig")
    print(f"{len(donnees)} phrases dans le fichier brut")

    # 1. On retire les phrases marquées comme abîmées.
    abimee = donnees["tags"].apply(lambda t: bool(set(t) & TAGS_PHRASES_ABIMEES))
    propres = donnees[~abimee].copy()
    print(f"{len(propres)} phrases propres (sans faute ni gros mot marqué)")

    # 2. On retire les doublons.
    propres["cle"] = propres["instruction"].apply(cle_doublon)
    propres = propres.drop_duplicates(subset="cle").drop(columns="cle")
    print(f"{len(propres)} phrases après suppression des doublons")

    # 3. On ajoute la catégorie du projet.
    propres["categorie"] = propres["intent"].apply(categorie)

    # 4. On réduit la catégorie "autre" à un maximum, tirée au hasard.
    #    random.seed(0) pour que le résultat soit toujours le même d'un
    #    lancement à l'autre.
    est_autre = propres["categorie"] == "autre"
    index_autre = list(propres.index[est_autre])
    random.seed(0)
    random.shuffle(index_autre)
    index_garde = index_autre[:MAX_PHRASES_AUTRE]
    final = pd.concat(
        [propres[~est_autre], propres.loc[index_garde]], ignore_index=True
    )

    print("\nRépartition finale par catégorie :")
    print(final["categorie"].value_counts())

    # 5. On corrige les pièges de traduction.
    final["texte_en"] = final["instruction"].str.split().str.join(" ").apply(corriger_pieges_traduction)

    # Cette correction peut rendre deux phrases identiques (ex. "challenge
    # an invoice" et "dispute an invoice" deviennent le même texte) :
    # on retire ces nouveaux doublons avant d'enregistrer.
    avant = len(final)
    final = final.drop_duplicates(subset="texte_en")
    if len(final) < avant:
        print(f"{avant - len(final)} doublons en plus retirés après correction")

    # On enregistre uniquement les colonnes utiles pour la suite.
    final[["intent", "categorie", "texte_en"]].to_csv(
        FICHIER_SORTIE, index=False, sep=";", encoding="utf-8-sig"
    )
    print(f"\n{len(final)} phrases enregistrées dans {FICHIER_SORTIE}")


if __name__ == "__main__":
    main()
