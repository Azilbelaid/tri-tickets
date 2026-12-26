"""
Étape 4 : préparation des données pour l'humeur du client.

Ce script part d'un fichier du jeu MultiLingualSentiment (avis en plusieurs
langues, avec leur humeur) et produit data/humeur_fr.csv : 9 000 avis
français, autant de négatifs que de neutres et de positifs.

Ce qu'il fait, dans l'ordre :
  1. Garde uniquement les avis Amazon en français (les autres sources sont
     des critiques de films et des tweets, trop loin d'un message client).
  2. Retire les doublons et les avis trop courts ou trop longs.
  3. Tire au hasard le même nombre d'avis pour chaque humeur.

Attention : "neutre" veut dire ici "avis mitigé" (du bon et du mauvais), pas
"simple question sans émotion".
"""

import pandas as pd

FICHIER_BRUT = "data/brut/humeur/validation.parquet"
FICHIER_SORTIE = "data/humeur_fr.csv"

AVIS_PAR_HUMEUR = 3000

# Un message client fait rarement plus de 100 mots, et moins de 4 mots
# ne suffisent pas pour juger l'humeur.
MOTS_MIN = 4
MOTS_MAX = 100

HUMEUR_EN_FRANCAIS = {
    "negative": "negatif",
    "neutral": "neutre",
    "positive": "positif",
}


def main():
    # 1. On ne charge que les avis Amazon en français.
    avis = pd.read_parquet(
        FICHIER_BRUT,
        filters=[("language", "==", "fr"), ("domain", "==", "amazon reviews")],
    )
    print(f"{len(avis)} avis Amazon en français")

    # 2. On met chaque avis sur une seule ligne, puis on retire les doublons
    #    et les avis trop courts ou trop longs.
    avis["texte"] = avis["text"].str.split().str.join(" ")
    avis = avis.drop_duplicates(subset="texte")
    nb_mots = avis["texte"].str.split().str.len()
    avis = avis[nb_mots.between(MOTS_MIN, MOTS_MAX)]
    print(f"{len(avis)} avis après nettoyage")

    # 3. On tire le même nombre d'avis par humeur. random_state=0 pour
    #    obtenir le même tirage à chaque lancement.
    avis["humeur"] = avis["label"].map(HUMEUR_EN_FRANCAIS)
    final = avis.groupby("humeur").sample(n=AVIS_PAR_HUMEUR, random_state=0)

    print("\nRépartition finale par humeur :")
    print(final["humeur"].value_counts())

    final[["humeur", "texte"]].to_csv(
        FICHIER_SORTIE, index=False, sep=";", encoding="utf-8-sig"
    )
    print(f"\n{len(final)} avis enregistrés dans {FICHIER_SORTIE}")


if __name__ == "__main__":
    main()
