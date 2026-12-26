"""
Étape 7bis : création de la page de graphiques.

Met les chiffres de images/donnees_graphiques.json (calculés par
11_donnees_graphiques.py) dans le modèle de page, et enregistre le résultat
dans images/page_graphiques.html.
"""

import json

DOSSIER = "images"


def main():
    with open(f"{DOSSIER}/donnees_graphiques.json", encoding="utf-8") as f:
        donnees = json.load(f)
    with open(f"{DOSSIER}/page_graphiques.modele.html", encoding="utf-8") as f:
        page = f.read()

    # La page n'affiche pas la liste des erreurs : on ne la met pas dedans.
    for tache in ["categorie", "humeur"]:
        for test in donnees[tache].values():
            for resultat in test.values():
                resultat.pop("erreurs")

    texte = json.dumps(donnees, ensure_ascii=False).replace("<", "\\u003c")
    with open(f"{DOSSIER}/page_graphiques.html", "w", encoding="utf-8") as f:
        f.write(page.replace("/*DONNEES*/", texte))
    print(f"Page enregistrée dans {DOSSIER}/page_graphiques.html")


if __name__ == "__main__":
    main()
