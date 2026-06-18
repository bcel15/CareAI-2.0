import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np 
import speech_recognition as sr
import pyttsx3
import time
import requests
import torch
import json
import os
import yaml
import re  
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# CONFIG  

with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)
    cfg.setdefault("risk_map", {})
    cfg.setdefault("severity_matrix", {}) 
    cfg.setdefault("generation", {
        "num_predict": 200,
        "temperature": 0.7,
        "top_p": 0.9
    })
    cfg.setdefault("risk_thresholds", {
        "decay_minutes": 10,
        "critical": 10,
        "declining": 5
    })
OLLAMA_URL  = cfg["ollama_url"]
MODEL_NAME  = cfg["model_name"]
MEMORY_FILE = cfg["memory_file"]

labels = [
    "loneliness","social_isolation","sadness","grief","anxiety","fear",
    "confusion","memory_loss","disorientation","frustration","helplessness",
    "boredom","fatigue","sleep_issue","health_concern","medication_issue",
    "appetite_loss","happiness","gratitude","neutral"
]

# LOAD MODEL

tokenizer = DistilBertTokenizer.from_pretrained("careai_model")
model = DistilBertForSequenceClassification.from_pretrained("careai_model")

# PERSISTENCE  

def load_memory():
    """Load saved memory from disk, or return defaults if none exists."""
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r") as f:
                data = json.load(f)
            print("💾 Memory loaded from previous session.")
            return data
        except Exception:
            pass
    return None

def save_memory():
    """Persist emotional memory, conversation history and user info to disk."""
    data = {
        "user_name": user_name,
        "has_nurse": has_nurse,
        "nurse_name": nurse_name,
        "family_name": family_name,
        "family_relation": family_relation,
        "emotional_memory": {
            k: v for k, v in emotional_memory.items()
            if k != "last_decay_time"  
        },
        "conversation_history": conversation_history[-20:] 
    }
    with open(MEMORY_FILE, "w") as f:
        json.dump(data, f, indent=2)

# USER SETUP

saved = load_memory()

if saved:
    user_name      = saved["user_name"]
    has_nurse      = saved["has_nurse"]
    nurse_name     = saved["nurse_name"]
    family_name    = saved["family_name"]
    family_relation = saved["family_relation"]
    print(f"👤 Welcome back, {user_name}!")
else:
    user_name = input("👤 Your name: ")
    has_nurse = input("Do you have a nurse? (yes/no): ").lower()
    nurse_name = input("Nurse name: ") if has_nurse == "yes" else None
    family_name = input("Family contact name: ")
    family_relation = input("Relation: ")

# MEMORY

if saved and "emotional_memory" in saved:
    emotional_memory = saved["emotional_memory"]
    emotional_memory["last_decay_time"] = time.time() 
else:
    emotional_memory = {
        "recent_emotions": [],
        "risk_score": 0.0,  
        "trend": "stable",
        "last_alert_time": 0,
        "last_decay_time": time.time()
    }

if saved and "conversation_history" in saved:
    conversation_history = saved["conversation_history"]
else:
    conversation_history = []

# EMOTION DETECTION & TIMELINE 

def predict_single_sentence_emotion(sentence_text):
    """Prédit l'émotion d'une seule phrase."""
    inputs = tokenizer(sentence_text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    logits = outputs.logits
    return labels[torch.argmax(logits).item()]

def analyze_text_timeline(text):
    """
    Découpe le texte en phrases, génère la timeline des émotions,
    extrait l'émotion dominante basée sur la sévérité maximale,
    et calcule le score de dérive (Emotion Drift).
    """
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    
    if not sentences:
        sentences = [text]
        
    timeline = []
    for sentence in sentences:
        emotion = predict_single_sentence_emotion(sentence)
        emotion = override_emotion_semantic(sentence, emotion)
        timeline.append(emotion)
        
    dominant_emotion = timeline[0]
    max_severity = -1
    for emotion in timeline:
        severity = cfg["severity_matrix"].get(emotion, 0)
        if severity > max_severity:
            max_severity = severity
            dominant_emotion = emotion
            
    first_emotion = timeline[0]
    last_emotion = timeline[-1]
    
    first_severity = cfg["severity_matrix"].get(first_emotion, 0)
    last_severity = cfg["severity_matrix"].get(last_emotion, 0)
    
    drift_score = float(last_severity - first_severity)
    
    return timeline, dominant_emotion, drift_score

# CONTRAST HANDLING (e.g. "I'm okay BUT I need someone")

CONTRAST_MARKERS = [" but ", " except ", " however ", " although ", " though "]

def split_on_contrast(text_lower):
    """If the sentence contains a contrast marker, return the part after it,
    since that's often where the real signal is hiding behind a reassurance.
    Otherwise return the full text."""
    for marker in CONTRAST_MARKERS:
        if marker in text_lower:
            return text_lower.split(marker, 1)[1]
    return text_lower

# RAMP-UP SÉMANTIQUE 

def override_emotion_semantic(sentence_input, emotion):
    """Garde la détection d'urgence mais locale à la phrase si le modèle hésite."""
    text_lower = sentence_input.lower()

    # We look at the part after a contrast marker first (e.g. "but"),
    # since that's usually what contradicts an initial reassurance
    relevant_part = split_on_contrast(text_lower)

    reassuring_patterns = [
        "i'm fine", "i am fine", "i'm okay", "i am okay", "i'm good",
        "no pain", "feeling better", "much better", "i'm great", "all good"
    ]

    need_help_patterns = [
        "need someone", "need help", "need somebody", "i'm scared",
        "i'm afraid", "feel alone", "feel lonely", "feeling lonely",
        "could use some company", "wish someone was here"
    ]

    # If a need is expressed, even after a reassurance, never override it away
    if any(p in relevant_part for p in need_help_patterns):
        if cfg["severity_matrix"].get(emotion, 0) < 3:
            if "alone" in relevant_part or "lonely" in relevant_part:
                return "loneliness"
            return "helplessness"
        return emotion

    # Reassurance alone, with nothing concerning behind it -> don't force anything
    if any(p in relevant_part for p in reassuring_patterns):
        return emotion

    urgent_words = ["help me", "in pain", "hurts", "emergency", "can't move",
                    "can't breathe", "i fell", "dizzy", "spinning"]
    if any(w in text_lower for w in urgent_words):
        # Si une détresse est exprimée sémantiquement, on force la classification critique
        if cfg["severity_matrix"].get(emotion, 0) < 4:
            return "health_concern"
    return emotion

# ESCALADE BEHAVIORALE

def is_escalating(user_input):
    keywords = [
        "so painful", "very painful", "help me", "can't move",
        "worse", "getting worse", "really bad", "too much pain"
    ]
    return any(k in user_input.lower() for k in keywords)


# NON-LINEAR RISK UPDATE
def update_memory_nonlinear(dominant_emotion, drift_score):
    memory = emotional_memory

    memory["recent_emotions"].append(dominant_emotion)
    if len(memory["recent_emotions"]) > 5:
        memory["recent_emotions"].pop(0)

    severity_weight = cfg["severity_matrix"].get(dominant_emotion, 0)

    if dominant_emotion in ("happiness", "gratitude", "neutral"):
        # Une émotion positive fait baisser le risque au lieu de l'augmenter
        relief_amount = cfg["risk_thresholds"].get("relief_amount", 3)
        memory["risk_score"] = max(0.0, memory["risk_score"] - relief_amount)
    else:
        acceleration_factor = 1.0 + max(0.0, drift_score)
        risk_increment = severity_weight * acceleration_factor
        memory["risk_score"] += risk_increment

    now = time.time()
    minutes_elapsed = (now - memory["last_decay_time"]) / 60
    decay_minutes = cfg["risk_thresholds"].get("decay_minutes", 10)

    if decay_minutes > 0:
        decay_amount = int(minutes_elapsed / decay_minutes)
    else:
        decay_amount = 0

    if decay_amount > 0:
        memory["risk_score"] = max(0.0, memory["risk_score"] - decay_amount)
        memory["last_decay_time"] = now

    if memory["risk_score"] > cfg["risk_thresholds"]["critical"]:
        memory["trend"] = "critical"
    elif memory["risk_score"] > cfg["risk_thresholds"]["declining"]:
        memory["trend"] = "declining"
    else:
        memory["trend"] = "stable"

# ALERT SYSTEM

def should_alert(user_input, timeline, dominant_emotion):
    memory = emotional_memory
    alerts = []

    text_lower = user_input.lower()
    relevant_part = split_on_contrast(text_lower)

    need_help_patterns = [
        "need someone", "need help", "need somebody", "i'm scared",
        "i'm afraid", "feel alone", "feel lonely", "feeling lonely",
        "could use some company", "wish someone was here"
    ]
    reassuring_patterns = [
        "i'm fine", "i am fine", "i'm okay", "i am okay",
        "no pain", "feeling better", "all good"
    ]

    expresses_need = any(p in relevant_part for p in need_help_patterns)
    explicit_reassurance = (
        any(p in text_lower for p in reassuring_patterns) and not expresses_need
    )

    if not explicit_reassurance:
        if "health_concern" in timeline or dominant_emotion == "health_concern":
            alerts += ["family"]
            if has_nurse == "yes":
                alerts += ["nurse"]

        if "medication_issue" in timeline or dominant_emotion == "medication_issue":
            if has_nurse == "yes":
                alerts.append("nurse")

        if is_escalating(user_input):
            alerts += ["family"]
            if has_nurse == "yes":
                alerts += ["nurse"]

    # An expressed need (even right after a reassurance) still triggers
    # a gentle alert, even if it's not a medical emergency
    if expresses_need:
        alerts.append("family")

    if memory["recent_emotions"].count("loneliness") >= 2: 
        alerts.append("family")

    if memory["trend"] == "critical" or memory["risk_score"] >= cfg["risk_thresholds"]["critical"]:
        alerts += ["family"]
        if has_nurse == "yes":
            alerts += ["nurse"]

    return list(set(alerts))

# ALERT MESSAGE

def build_alert(name, emotion):
    if emotion == "loneliness":
        return f"{name} is feeling very lonely and would really appreciate a call."
    if emotion == "health_concern":
        return f"{name} may not be feeling well physically. Please check on them as soon as possible."
    if emotion == "medication_issue":
        return f"{name} may have missed their medication. Please check on them."
    return f"{name} may need support right now."

# OLLAMA CALL

def ask_mistral(prompt):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": cfg["generation"]["num_predict"],
                "temperature": cfg["generation"]["temperature"],
                "top_p":       cfg["generation"]["top_p"],
                "stop": ["\n\n", "User:", "AI:"]
            }
        }, timeout=120
    )

    if response.status_code != 200:
        return "Error"

    data = response.json()
    text = data.get("response", "").strip()

    if text and text[-1] not in [".", "!", "?"]:
        text += "..."

    return text

# RESPONSE GENERATION & ENRICHED PROMPTING 

def generate_response(user_input):

    timeline, dominant_emotion, drift_score = analyze_text_timeline(user_input)

    update_memory_nonlinear(dominant_emotion, drift_score)
    
    alerts = should_alert(user_input, timeline, dominant_emotion)

    conversation_history.append(f"User: {user_input}")
    if len(conversation_history) > 50:
        conversation_history[:] = conversation_history[-50:]
  
    history_text = "\n".join(conversation_history[-10:])

    prompt = f"""
You are a caring companion for an elderly person named {user_name}.

Rules:
- Remember everything the user tells you (name, preferences, stories)
- If the user corrects their name, use the new one from that point on
- Speak naturally like a human
- Keep responses short (2-3 sentences max)
- Always finish your sentences
- Never cut your response
- Be warm and supportive
- CRITICAL: Adapt your tone safely according to the clinical risk state. Do not give medical advice.

Enriched Diagnostic Block:
- Emotion Timeline: {', '.join(timeline)}
- Dominant Detected Emotion: {dominant_emotion}
- Calculated Intra-Message Drift Score: {drift_score:.2f} (positive means emotional escalation within this turn)
- Structural System Risk State: {emotional_memory['trend'].upper()} (Current Risk Score: {emotional_memory['risk_score']:.2f})
- Recent History Trend: {', '.join(emotional_memory['recent_emotions']) if emotional_memory['recent_emotions'] else 'None'}

Conversation so far:
{history_text}

Response:
"""

    response = ask_mistral(prompt)
    conversation_history.append(f"AI: {response}")
    save_memory()

    return response, dominant_emotion, alerts

# SPEECH RECOGNITION

def listen():
    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            print("🎤 Speak...")
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=6)

        text = recognizer.recognize_google(audio)
        print("You:", text)
        time.sleep(0.3)
        return text
    except Exception as e:
        print("❌ Error:", e)
        return ""

# TTS

def speak(text):
    clean_text = text.replace("\n", " ").strip()
    try:
        local_engine = pyttsx3.init()
        local_engine.setProperty('rate', 165)
        local_engine.setProperty('volume', 1.0)
        voices = local_engine.getProperty('voices')
        for voice in voices:
            if "en" in voice.languages or "english" in voice.name.lower():
                local_engine.setProperty('voice', voice.id)
                break
                
        local_engine.say(clean_text)        
        local_engine.runAndWait()
        
        del local_engine
    except Exception as e:
        print("❌ TTS error:", e)

# CHAT LOOP

print("\n💬 CareAI ready. Type 'quit' to exit.\n")

while True:
    user_input = listen()

    if user_input == "":
        continue

    if user_input.lower() == "quit":
        break

    response, emotion, alerts = generate_response(user_input)

    print(f"\nAI: {response}")
    print(f"(detected dominant emotion: {emotion})")
    speak(response)

    if alerts:
        msg = build_alert(user_name, emotion)
        for a in alerts:
            if a == "family":
                print(f"📩 Alert sent to {family_relation} ({family_name}): {msg}")
            if a == "nurse" and has_nurse == "yes":
                print(f"📩 Alert sent to nurse ({nurse_name}): {msg}")
    print()