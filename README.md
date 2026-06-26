# Assistant vocal pour personnes âgées 👵🧓🎙️

Projet **AI for Good** avec données imaginées pour créer un assistant vocal simple destiné aux personnes âgées.

## Objectif

Ce projet simule un assistant vocal capable de comprendre des phrases simples et de les classer en intentions :

- rappel de médicament ;
- appel à un proche ;
- demande d'aide ;
- météo ;
- rendez-vous ;
- urgence ;
- activité quotidienne ;
- message de réconfort.

> ⚠️ Les données sont fictives. Le projet est pédagogique et ne remplace pas un service médical ou d'urgence réel.

## Fonctionnalités

- Génération d'un dataset fictif de commandes vocales transcrites en texte.
- Entraînement d'un modèle NLP simple.
- Classification de l'intention.
- Réponse automatique adaptée.
- Simulation d'un assistant conversationnel.
- Notebook Google Colab inclus.
- Structure prête pour GitHub.

## Structure

```text
senior_voice_assistant_project/
├── data/
│   └── senior_voice_commands_fake_dataset.csv
├── notebooks/
│   └── senior_voice_assistant_colab.ipynb
├── outputs/
├── src/
│   ├── generate_fake_data.py
│   ├── train_intent_model.py
│   ├── assistant_demo.py
│   └── utils.py
├── requirements.txt
├── README.md
└── .github/workflows/python-check.yml
```

## Installation

```bash
pip install -r requirements.txt
```

## Exécution locale

```bash
python src/generate_fake_data.py
python src/train_intent_model.py
python src/assistant_demo.py
```

## Utilisation dans Colab

Ouvre :

```text
notebooks/senior_voice_assistant_colab.ipynb
```

Puis exécute les cellules.

## Modèle utilisé

Le projet utilise :

- TF-IDF pour transformer les phrases en nombres ;
- Logistic Regression pour classifier l'intention ;
- scikit-learn Pipeline ;
- sauvegarde du modèle avec Joblib.

## Exemple

Phrase :

```text
J'ai oublié si j'ai pris mon médicament ce matin
```

Intention prédite :

```text
medication_reminder
```

Réponse :

```text
Je peux vous rappeler de vérifier votre pilulier. En cas de doute, contactez votre pharmacien ou votre médecin.
```

## Améliorations possibles

- Ajouter reconnaissance vocale réelle avec Whisper.
- Ajouter synthèse vocale avec pyttsx3 ou gTTS.
- Ajouter une interface Streamlit.
- Ajouter un bouton d'urgence.
- Ajouter intégration calendrier.
- Ajouter détection de détresse émotionnelle.
- Ajouter support français/anglais.
- Ajouter alertes aux proches avec consentement.

## Sécurité

Pour les urgences, le système doit toujours recommander d'appeler les services d'urgence locaux.  
Ce projet est une démonstration éducative.

## Licence

MIT
