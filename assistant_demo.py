from joblib import load
from utils import OUTPUT_DIR

MODEL_PATH = OUTPUT_DIR / "senior_voice_intent_model.joblib"

RESPONSES = {
    "medication_reminder": "Je peux vous rappeler de vérifier votre pilulier. En cas de doute, contactez votre pharmacien ou votre médecin.",
    "call_family": "D'accord. Je peux préparer l'appel à votre proche.",
    "ask_help": "Je suis là pour vous aider. Voulez-vous contacter un proche aidant ?",
    "emergency": "Cela peut être urgent. Appelez immédiatement les services d'urgence locaux ou demandez à quelqu'un près de vous de le faire.",
    "weather": "Je peux vérifier la météo dans une version connectée. Pensez à vous habiller chaudement si vous sortez.",
    "appointment": "Je peux vérifier votre calendrier dans une version connectée et vous rappeler vos rendez-vous.",
    "daily_activity": "Très bien. Je peux vous aider à suivre votre routine quotidienne.",
    "comfort": "Je suis là avec vous. Vous n'êtes pas seul(e). Prenons une grande respiration ensemble.",
}

def assistant_reply(text):
    model = load(MODEL_PATH)
    intent = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    confidence = max(probabilities)
    response = RESPONSES.get(intent, "Je n'ai pas bien compris. Pouvez-vous répéter ?")
    return intent, confidence, response

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Lance d'abord : python src/train_intent_model.py")

    examples = [
        "Je suis tombé dans la cuisine",
        "Rappelle-moi mes médicaments ce soir",
        "Appelle ma fille s'il te plaît",
        "Je me sens seul aujourd'hui",
    ]

    for text in examples:
        intent, confidence, response = assistant_reply(text)
        print("\\nPhrase :", text)
        print("Intention :", intent)
        print("Confiance :", round(float(confidence), 3))
        print("Réponse :", response)

if __name__ == "__main__":
    main()
