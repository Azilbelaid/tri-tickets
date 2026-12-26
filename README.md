# Tri automatique de messages clients

Un outil qui lit un message client en français et trouve :

1. **sa catégorie** : réclamation, facture, problème technique, résiliation ou autre ;
2. **l'humeur du client** : négatif, neutre ou positif ;
3. **le service** à qui l'envoyer.

**[Essayer la démo en ligne](https://azil231-tri-tickets.hf.space)** (gratuit, sans compte)

Sur un PC portable, la réponse arrive en environ 0,1 seconde, sans carte graphique et sans envoyer le message sur internet.

![Capture de la démo](images/demo.jpg)

## Résultats

Deux modèles sont comparés sur les mêmes données : un modèle simple (TF-IDF + régression logistique) et CamemBERT, un modèle de langage français que j'ai adapté à cette tâche (fine-tuning).

Part de messages bien classés sur **40 avis clients jamais vus** pendant l'entraînement :

| | Au hasard | Modèle simple | CamemBERT |
|---|---|---|---|
| Catégorie | 20 % | 70 % | **80 %** |
| Humeur | 33 % | 40 % | **83 %** |

Sur 125 messages écrits pour ce projet, CamemBERT atteint 89 % pour la catégorie, contre 69 % pour le modèle simple.

## Ce que j'ai appris

**Un très bon score peut être trompeur.** Mon premier modèle avait 99 % sur des phrases mises de côté dans le jeu de données, mais seulement 30 % sur des messages plus réalistes. Les données d'origine étaient trop répétitives : 1 805 phrases, mais seulement 260 mots différents.

**La variété des données compte plus que leur quantité.** Avec 450 phrases plus variées au lieu de 1 444, le même modèle simple est passé de 30 % à 75 % sur ces messages.

**Tester sur de vrais avis révèle d'autres défauts.** CamemBERT prenait les clients contents pour des clients à problème (« aucun souci avec ma box » devenait une panne). J'ai ajouté 80 phrases, dont 40 de clients satisfaits. Sur les 40 avis jamais vus, il est passé de 50 % à 80 %.

**Le modèle simple repère des mots, CamemBERT tient compte de la phrase.** Le premier s'appuie en partie sur des petits mots comme « votre » ou « sur » :

![Données, scores et mots importants du modèle simple](images/modele_tfidf.png)

Ce graphique montre le modèle simple dans sa version actuelle, après l'ajout des clients satisfaits. Il gagne sur les avis clients, mais perd quelques points sur les 125 messages (69 %).

## Limites

- **Le test principal est petit** : 40 avis, tous sur la télécom. La banque et l'assurance n'ont pas été évaluées.
- **Une partie des tests ressemble à l'entraînement** : les 125 messages et les phrases ajoutées ont été écrits pour ce projet, dans un style proche. Le score de 89 % est donc sans doute trop optimiste.
- **Aucun vrai ticket d'entreprise** n'a été utilisé. Ce serait la première amélioration à faire.
- **Le modèle peut se tromper en étant sûr de lui** : sa confiance ne suffit pas pour repérer ses erreurs.

## Essayer la démo

Il faut Python 3 et environ 2 Go d'espace libre. Les modèles entraînés sont trop lourds pour GitHub (425 Mo chacun) : il faut les entraîner une fois.

**1. Installer les bibliothèques** (commandes pour Windows, dans PowerShell) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. Télécharger CamemBERT et les avis pour l'humeur :**

```powershell
hf download almanach/camembert-base --exclude "*.bin" --exclude "*.h5" --local-dir modeles/camembert-base
hf download clapAI/MultiLingualSentiment data/validation-00000-of-00001.parquet --repo-type dataset --local-dir data/brut/humeur
Move-Item data/brut/humeur/data/validation-00000-of-00001.parquet data/brut/humeur/validation.parquet
```

**3. Entraîner les deux modèles** (environ 10 minutes, puis 1 heure, sur un PC portable) :

```powershell
python code/07_entrainer_camembert.py
python code/05_preparer_humeur.py
python code/10_entrainer_humeur.py
```

**4. Lancer la démo :**

```powershell
streamlit run app.py
```

Pour l'adapter à une entreprise, il suffit de changer les noms des services et les exemples au début de [app.py](app.py).

## Organisation du projet

| Fichier | Rôle |
|---|---|
| `app.py` | La démo Streamlit, à lancer sur son PC |
| `demo_en_ligne/` | La même démo écrite avec Gradio, hébergée sur Hugging Face |
| `code/01` et `02` | Nettoyer les données, puis les traduire en français |
| `code/03` et `04` | Premier modèle simple, et son test sur des messages réalistes |
| `code/05` | Préparer les avis pour l'humeur |
| `code/06` | Modèle simple entraîné sur des phrases plus variées |
| `code/07` et `08` | Entraîner CamemBERT sur la catégorie, et le comparer au modèle simple |
| `code/10` | Entraîner et évaluer CamemBERT sur l'humeur |
| `code/09`, `11` et `12` | Créer les graphiques |

Les avis clients utilisés comme test ne sont pas publiés ici, car ils ont été écrits par d'autres personnes. Le script 11, qui en a besoin, ne peut donc pas être relancé tel quel.

## Sources

- [Bitext telco](https://huggingface.co/datasets/bitext/Bitext-telco-llm-chatbot-training-dataset) (licence CDLA-Sharing 1.0) : phrases de clients en anglais, nettoyées et traduites. Les fichiers `data/a_traduire.csv` et `data/tickets_categorie_fr.csv` en sont tirés et gardent cette licence.
- [MultiLingualSentiment](https://huggingface.co/datasets/clapAI/MultiLingualSentiment) : avis Amazon en français, pour l'humeur. Non inclus dans ce dépôt.
- [CamemBERT](https://huggingface.co/almanach/camembert-base) (licence MIT) : le modèle de langage de départ.
- [opus-mt-tc-big-en-fr](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-fr) : le traducteur anglais-français.

## Auteur

Belaid Azil, étudiant en M1 Algorithmes et Systèmes Intelligents à l'Université de Caen. Je cherche un stage en IA / data de 3 à 4 mois à partir de mai 2027.
