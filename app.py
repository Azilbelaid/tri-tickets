"""
Démo : tri automatique de messages clients.

On colle un message, et la démo donne sa catégorie, l'humeur du client et le
service à qui l'envoyer.

Pour la lancer : streamlit run app.py
"""

import time

import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELE_CATEGORIE = "modeles/camembert_categorie"
MODELE_HUMEUR = "modeles/camembert_humeur"

NOMS_CATEGORIES = {
    "reclamation": "Réclamation",
    "facture": "Facture",
    "technique": "Problème technique",
    "resiliation": "Résiliation",
    "autre": "Autre demande",
}
NOMS_HUMEURS = {"negatif": "Négatif", "neutre": "Neutre", "positif": "Positif"}

# Le service se déduit de la catégorie. Pour adapter la démo à une
# entreprise, il suffit de changer les noms ici.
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

EXEMPLES = {
    "Télécom": [
        "Ma box ne marche plus depuis trois jours, c'est inadmissible !",
        "Bonjour, je ne comprends pas les 12 euros en plus sur ma facture.",
        "La fibre est installée et tout fonctionne, merci au technicien !",
    ],
    "Banque": [
        "L'application se ferme dès que je veux faire un virement.",
        "Je change de banque, comment fermer mon compte courant ?",
        "Quels papiers faut-il pour ouvrir un livret à ma fille ?",
    ],
    "Assurance": [
        "Mon dossier de sinistre traîne depuis deux mois et personne ne me répond !",
        "Pourquoi ma cotisation a-t-elle augmenté cette année ?",
        "J'ai vendu ma voiture, je veux arrêter le contrat.",
    ],
}


@st.cache_resource(show_spinner="Chargement des modèles...")
def charger(dossier):
    """Charge un modèle une seule fois, puis le garde en mémoire."""
    tokeniseur = AutoTokenizer.from_pretrained(dossier)
    modele = AutoModelForSequenceClassification.from_pretrained(dossier)
    modele.eval()
    return tokeniseur, modele


def deviner(dossier, message):
    """Renvoie la réponse du modèle et sa confiance, entre 0 et 1."""
    tokeniseur, modele = charger(dossier)
    entree = tokeniseur(message, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        confiances = modele(**entree).logits.softmax(dim=1)[0]
    numero = confiances.argmax().item()
    return modele.config.id2label[numero], confiances[numero].item()


def choisir_exemple(texte):
    st.session_state.message = texte
    st.session_state.analyser = True


st.set_page_config(page_title="Tri de messages clients", layout="centered")
charger(MODELE_CATEGORIE)
charger(MODELE_HUMEUR)

st.title("Tri de messages clients")
st.write("Collez un message : la démo trouve sa catégorie, l'humeur du client et le bon service.")

secteur = st.segmented_control("Secteur", list(SERVICES), default="Télécom") or "Télécom"

message = st.text_area("Message du client", key="message", height=130)
clic = st.button("Analyser", type="primary")

if clic or st.session_state.pop("analyser", False):
    if not message.strip():
        st.warning("Écrivez d'abord un message.")
    else:
        debut = time.time()
        categorie, confiance_categorie = deviner(MODELE_CATEGORIE, message)
        humeur, confiance_humeur = deviner(MODELE_HUMEUR, message)
        duree = time.time() - debut

        with st.container(border=True):
            st.caption("À envoyer à")
            st.subheader(SERVICES[secteur][categorie])
            gauche, droite = st.columns(2)
            gauche.metric("Catégorie", NOMS_CATEGORIES[categorie])
            gauche.caption(f"Confiance : {confiance_categorie:.0%}")
            droite.metric("Humeur du client", NOMS_HUMEURS[humeur])
            droite.caption(f"Confiance : {confiance_humeur:.0%}")
        duree_affichee = f"{duree:.2f}".replace(".", ",")
        st.caption(
            f"Analysé en {duree_affichee} seconde. Le modèle peut se tromper, "
            "même quand sa confiance est élevée."
        )

st.caption("Exemples à cliquer")
for exemple in EXEMPLES[secteur]:
    st.button(exemple, on_click=choisir_exemple, args=(exemple,), width="stretch")
