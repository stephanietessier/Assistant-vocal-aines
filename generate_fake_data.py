import random
import pandas as pd
from utils import DATA_DIR

random.seed(42)

INTENT_TEMPLATES = {
    "medication_reminder": [
        "Rappelle-moi de prendre mon médicament",
        "Est-ce que j'ai pris mes pilules ce matin",
        "Je dois prendre mon traitement à quelle heure",
        "Aide-moi à ne pas oublier mon médicament",
        "Il faut me rappeler mes comprimés",
        "Rappel pour mes médicaments du soir",
    ],
    "call_family": [
        "Appelle ma fille s'il te plaît",
        "Je veux parler à mon fils",
        "Peux-tu appeler mon petit-fils",
        "Contacte ma soeur",
        "J'aimerais appeler ma famille",
        "Téléphone à mon proche aidant",
    ],
    "ask_help": [
        "J'ai besoin d'aide",
        "Peux-tu m'aider",
        "Je ne sais pas quoi faire",
        "Aide-moi s'il te plaît",
        "Je suis perdu",
        "Je veux demander de l'assistance",
    ],
    "emergency": [
        "Je suis tombé",
        "J'ai mal à la poitrine",
        "Appelle les secours",
        "C'est une urgence",
        "Je ne peux pas me relever",
        "J'ai beaucoup de difficulté à respirer",
    ],
    "weather": [
        "Quel temps fait-il aujourd'hui",
        "Est-ce qu'il va pleuvoir",
        "Quelle est la météo",
        "Fait-il froid dehors",
        "Dois-je prendre un manteau",
        "Y aura-t-il de la neige",
    ],
    "appointment": [
        "Ai-je un rendez-vous aujourd'hui",
        "Rappelle-moi mon rendez-vous chez le médecin",
        "Quand est mon prochain rendez-vous",
        "Est-ce que j'ai une visite médicale",
        "Note mon rendez-vous demain",
        "Je veux vérifier mon calendrier",
    ],
    "daily_activity": [
        "Rappelle-moi de boire de l'eau",
        "Je dois faire ma marche",
        "Rappelle-moi de manger",
        "Est-ce l'heure de me lever",
        "Rappelle-moi d'arroser les plantes",
        "Aide-moi avec ma routine du matin",
    ],
    "comfort": [
        "Je me sens seul",
        "Parle-moi un peu",
        "Je suis triste aujourd'hui",
        "Raconte-moi quelque chose de gentil",
        "J'ai besoin d'être rassuré",
        "Tiens-moi compagnie",
    ],
}

NOISE_PREFIXES = ["", "bonjour ", "s'il te plaît ", "assistant ", "allo ", "excuse-moi "]
NOISE_SUFFIXES = ["", " merci", " maintenant", " aujourd'hui", " si possible", " rapidement"]

def generate_dataset(copies_per_template=18):
    rows = []
    for intent, templates in INTENT_TEMPLATES.items():
        for phrase in templates:
            for _ in range(copies_per_template):
                text = random.choice(NOISE_PREFIXES) + phrase + random.choice(NOISE_SUFFIXES)
                rows.append({
                    "transcription": text.strip(),
                    "intent": intent
                })
    random.shuffle(rows)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = generate_dataset()
    output = DATA_DIR / "senior_voice_commands_fake_dataset.csv"
    df.to_csv(output, index=False)
    print(f"Dataset créé : {output}")
    print(df.head())
    print(df["intent"].value_counts())
