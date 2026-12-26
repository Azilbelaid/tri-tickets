"""
Démo en ligne : tri automatique de messages clients.

C'est la même démo que app.py (Streamlit), écrite avec Gradio pour être
hébergée gratuitement sur Hugging Face.
"""

import os

import gradio as gr
import spaces
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# En ligne, Hugging Face place les modèles dans /modeles.
# Sur mon ordinateur, ils sont dans le dossier modeles du projet.
DOSSIER = "/modeles" if os.path.isdir("/modeles/categorie") else "modeles"
PREFIXE = "" if DOSSIER == "/modeles" else "camembert_"

NOMS_CATEGORIES = {
    "reclamation": "Réclamation",
    "facture": "Facture",
    "technique": "Problème technique",
    "resiliation": "Résiliation",
    "autre": "Autre demande",
}
NOMS_HUMEURS = {"negatif": "Négatif", "neutre": "Neutre", "positif": "Positif"}

# Le service se déduit de la catégorie.
SERVICES = {
    "Télécom": {
        "reclamation": "Service réclamations",
        "facture": "Service facturation",
        "technique": "Support technique",
        "resiliation": "Service fidélisation",
        "autre": "Accueil client",
    },
    "Banque": {
        "reclamation": "Service réclamations",
        "facture": "Service comptes et tarifs",
        "technique": "Support appli et cartes",
        "resiliation": "Service clôture de compte",
        "autre": "Conseiller en agence",
    },
    "Assurance": {
        "reclamation": "Service réclamations",
        "facture": "Service cotisations",
        "technique": "Support espace client",
        "resiliation": "Service résiliations",
        "autre": "Conseiller assurance",
    },
}

EXEMPLES = [
    ["Ma box ne marche plus depuis trois jours, c'est inadmissible !", "Télécom"],
    ["Bonjour, je ne comprends pas les 12 euros en plus sur ma facture.", "Télécom"],
    ["La fibre est installée et tout fonctionne, merci au technicien !", "Télécom"],
    ["Je change de banque, comment fermer mon compte courant ?", "Banque"],
    ["Mon dossier de sinistre traîne depuis deux mois et personne ne me répond !", "Assurance"],
]

def charger(nom, appareil):
    """Charge un modèle et son découpeur de texte."""
    dossier = f"{DOSSIER}/{PREFIXE}{nom}"
    tokeniseur = AutoTokenizer.from_pretrained(dossier)
    modele = AutoModelForSequenceClassification.from_pretrained(dossier)
    return tokeniseur, modele.to(appareil).eval()


# Une copie des modèles sur le processeur, et une sur la carte graphique si elle existe.
CARTE = "cuda" if torch.cuda.is_available() else "cpu"
MODELES = {
    appareil: [charger("categorie", appareil), charger("humeur", appareil)]
    for appareil in {"cpu", CARTE}
}


def confiances(tokeniseur, modele, message):
    """Renvoie la confiance du modèle, entre 0 et 1, pour chaque réponse."""
    entree = tokeniseur(message, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        scores = modele(**entree.to(modele.device)).logits.softmax(dim=1)[0].tolist()
    return {modele.config.id2label[i]: score for i, score in enumerate(scores)}


@spaces.GPU(duration=5)  # prête une carte graphique pendant 5 secondes au plus
def deviner_sur_carte(message):
    return [confiances(*modele, message) for modele in MODELES[CARTE]]


def deviner(message):
    """Utilise la carte graphique, ou le processeur si elle n'est pas disponible."""
    try:
        return deviner_sur_carte(message)
    except Exception as erreur:
        # Hugging Face limite le nombre d'essais gratuits par visiteur sur la carte.
        print("Calcul sur le processeur :", type(erreur).__name__)
        return [confiances(*modele, message) for modele in MODELES["cpu"]]


def analyser(message, secteur):
    if not message.strip():
        raise gr.Error("Écrivez d'abord un message.", print_exception=False)
    categories, humeurs = deviner(message)
    categorie = max(categories, key=categories.get)
    return (
        SERVICES[secteur][categorie],
        {NOMS_CATEGORIES[nom]: score for nom, score in categories.items()},
        {NOMS_HUMEURS[nom]: score for nom, score in humeurs.items()},
    )


with gr.Blocks(title="Tri de messages clients") as demo:
    gr.Markdown(
        "# Tri de messages clients\n"
        "Collez un message : la démo trouve sa catégorie, l'humeur du client et le bon service."
    )
    secteur = gr.Radio(list(SERVICES), value="Télécom", label="Secteur")
    message = gr.Textbox(label="Message du client", lines=4, max_length=1000)
    bouton = gr.Button("Analyser", variant="primary")

    service = gr.Textbox(label="À envoyer à", interactive=False)
    with gr.Row():
        categorie = gr.Label(label="Catégorie", num_top_classes=3)
        humeur = gr.Label(label="Humeur du client")

    gr.Examples(EXEMPLES, [message, secteur], label="Exemples à cliquer, puis « Analyser »")
    gr.Markdown(
        "Le modèle peut se tromper, même quand sa confiance est élevée. "
        "N'écrivez pas de données personnelles.\n\n"
        "[Code et explications sur GitHub](https://github.com/Azilbelaid/tri-tickets)"
    )

    bouton.click(analyser, [message, secteur], [service, categorie, humeur])

if __name__ == "__main__":
    demo.launch()
