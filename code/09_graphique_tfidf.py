"""
Graphique qui résume la partie TF-IDF + régression logistique.

En haut : les phrases par catégorie, la richesse du vocabulaire, et le score
avant / après l'ajout de phrases variées. En bas : les mots qui pèsent le plus
dans la décision du modèle, pour chaque catégorie.

L'image est enregistrée dans images/modele_tfidf.png.
"""

import os

import joblib
import matplotlib

matplotlib.use("Agg")  # crée l'image sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import recall_score

FICHIER_IMAGE = "images/modele_tfidf.png"
NB_MOTS = 7

BLEU = "#257de0"
GRIS = "#c2c2c2"
ENCRE = "#191919"
ENCRE_CLAIRE = "#666666"

NOMS = {
    "reclamation": "Réclamation",
    "facture": "Facture",
    "technique": "Technique",
    "resiliation": "Résiliation",
    "autre": "Autre",
}
CATEGORIES = list(NOMS)


def lire(fichier):
    return pd.read_csv(fichier, sep=";", encoding="utf-8-sig")


def nettoyer_axe(axe, titre):
    axe.set_title(titre, loc="left", fontsize=12, fontweight="bold", color=ENCRE, pad=12)
    axe.spines[["top", "right", "bottom"]].set_visible(False)
    axe.spines["left"].set_color(GRIS)
    axe.tick_params(length=0, labelsize=10.5, labelcolor=ENCRE)
    axe.set_xticks([])


def barres(axe, noms, valeurs, titre, textes, couleurs=BLEU):
    """Barres horizontales avec la valeur écrite au bout."""
    dessin = axe.barh(noms, valeurs, color=couleurs, height=0.6)
    axe.bar_label(dessin, labels=textes, padding=4, fontsize=10, color=ENCRE)
    axe.invert_yaxis()
    axe.set_xlim(0, max(valeurs) * 1.25)
    nettoyer_axe(axe, titre)


def main():
    bitext = lire("data/tickets_categorie_fr.csv")
    test = lire("data/test_realiste.csv")
    avant = joblib.load("modeles/modele_simple.joblib")
    apres = joblib.load("modeles/modele_simple_enrichi.joblib")
    noms = list(NOMS.values())

    figure = plt.figure(figsize=(15, 9.5), facecolor="white")
    grille = figure.add_gridspec(
        2, 1, hspace=0.42, top=0.84, bottom=0.05, left=0.075, right=0.98
    )
    haut = grille[0].subgridspec(1, 3, wspace=0.42)
    bas = grille[1].subgridspec(1, 5, wspace=0.75)

    figure.text(0.02, 0.955, "Modèle simple : TF-IDF + régression logistique",
                fontsize=18, fontweight="bold", color=ENCRE)
    figure.text(0.02, 0.918, "Avant : entraîné sur Bitext seul.  Après : entraîné sur "
                "430 phrases variées + 100 phrases Bitext.", fontsize=11.5, color=ENCRE_CLAIRE)

    # 1. Nombre de phrases Bitext par catégorie.
    nombres = bitext["categorie"].value_counts()[CATEGORIES]
    barres(figure.add_subplot(haut[0]), noms, nombres,
           f"1. Les {len(bitext)} phrases Bitext", nombres)

    # 2. Nombre de mots différents connus par chaque modèle.
    vocabulaire = [len(m["tfidf"].vocabulary_) for m in (avant, apres)]
    axe = figure.add_subplot(haut[1])
    barres(axe, ["Avant", "Après"], vocabulaire,
           "2. Mots différents connus du modèle", vocabulaire, [GRIS, BLEU])
    axe.set_ylim(1.9, -0.9)

    # 3. Part des messages réalistes bien classés, avant et après.
    axe = figure.add_subplot(haut[2])
    lignes = noms + ["TOTAL"]
    for decalage, modele, couleur, nom in [(-0.2, avant, GRIS, "Avant"), (0.2, apres, BLEU, "Après")]:
        predictions = modele.predict(test["texte"])
        scores = list(recall_score(test["categorie"], predictions, labels=CATEGORIES, average=None))
        scores.append((predictions == test["categorie"]).mean())
        positions = [i + decalage for i in range(len(lignes))]
        dessin = axe.barh(positions, scores, height=0.36, color=couleur, label=nom)
        axe.bar_label(dessin, labels=[f"{s:.0%}" for s in scores], padding=4, fontsize=9.5, color=ENCRE)
    axe.set_yticks(range(len(lignes)), lignes)
    axe.invert_yaxis()
    axe.set_xlim(0, 1.2)
    nettoyer_axe(axe, f"3. Bien classés sur {len(test)} messages")
    axe.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=10)

    # 4. Mots qui poussent le plus vers chaque catégorie, même échelle partout.
    mots = apres["tfidf"].get_feature_names_out()
    classifieur = apres["classifieur"]
    poids_max = classifieur.coef_.max()
    figure.text(0.02, 0.425, "4. Les mots qui pèsent le plus dans la décision (modèle « après »)",
                fontsize=12, fontweight="bold", color=ENCRE)
    for colonne, categorie in enumerate(CATEGORIES):
        poids = classifieur.coef_[list(classifieur.classes_).index(categorie)]
        meilleurs = poids.argsort()[::-1][:NB_MOTS]
        axe = figure.add_subplot(bas[colonne])
        barres(axe, mots[meilleurs], poids[meilleurs], NOMS[categorie],
               [f"{p:.1f}" for p in poids[meilleurs]])
        axe.set_xlim(0, poids_max * 1.25)

    os.makedirs("images", exist_ok=True)
    figure.savefig(FICHIER_IMAGE, dpi=130)
    print(f"Graphique enregistré dans {FICHIER_IMAGE}")


if __name__ == "__main__":
    main()
