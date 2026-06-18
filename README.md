# CareAI

CareAI is an AI-powered voice companion designed for older adults who live alone and may need emotional reassurance, routine support, and early detection of fragile situations such as loneliness, confusion, missed medication, or physical discomfort.

The project combines a voice interface, a fine-tuned DistilBERT classifier, a local Mistral model through Ollama, persistent emotional memory with an evolving risk score, and a rule-based alert system. Its goal is not only to answer questions, but to provide human-centered support over time while preserving dignity and autonomy.

## Project Goal

The purpose of CareAI is to support seniors through natural conversation and detect weak signals that may indicate emotional distress or health-related concerns. Instead of reacting only to emergencies, the system tracks patterns over time (repeated loneliness, emotional escalation, a rising risk score) and alerts a family member or nurse only when it's actually warranted.

## Main Features

- Voice-based interaction (speech recognition + text-to-speech) for accessible communication
- Local LLM response generation using Mistral via Ollama
- Sentence-by-sentence emotion/risk classification using a fine-tuned DistilBERT model
- Per-message emotion timeline: the input is split into sentences, the dominant emotion is selected by maximum severity, and an intra-message drift score is computed (escalation between the first and last sentence)
- Semantic rule layer for contrast handling ("I'm fine, **but** I need someone") so a reassurance never masks a real need expressed right after it
- Behavioral escalation detection (repeated pain/urgency keywords across the conversation)
- Non-linear risk score: severity-weighted increments accelerated by drift, relief on positive emotions, and natural decay over time
- Persistent memory across sessions (user profile, emotional memory, conversation history)
- Selective alerting to family and/or a nurse, triggered by critical keywords, an underlying risk trend, or an explicitly expressed need

## Target User

CareAI was designed around the persona of an older adult living alone who:

- prefers speaking over typing
- may feel lonely or anxious
- may forget medication
- may struggle with complex digital interfaces
- still wants to remain independent

## System Architecture

The application follows a hybrid architecture:

1. The user speaks to the assistant.
2. Speech is transcribed into text (`speech_recognition`).
3. The text is split into sentences, each classified by DistilBERT.
4. A semantic rule layer corrects or reinforces the detected emotion (contrast markers, urgency keywords, expressed needs).
5. The dominant emotion and intra-message drift score are computed.
6. The overall risk score is updated non-linearly (acceleration, relief, decay).
7. Mistral generates a short, warm, contextual response, enriched with a diagnostic block (emotion timeline, risk score, trend).
8. Memory (profile, emotions, history) is saved to disk.
9. If needed, an alert is triggered for family and/or a nurse.
10. The response is read aloud (`pyttsx3`).

## Technologies Used

- Python
- `speech_recognition`
- `pyttsx3`
- Hugging Face Transformers (DistilBERT)
- Ollama + Mistral
- YAML for configuration
- JSON for training data and persistent memory

## Configuration

System parameters are centralized in `config.yaml`:

- `ollama_url`, `model_name`, `memory_file`
- `severity_matrix`: severity weight assigned to each detected emotion
- `risk_thresholds`: risk thresholds (`critical`, `declining`), decay duration (`decay_minutes`), relief amount (`relief_amount`)
- `generation`: LLM generation parameters (`num_predict`, `temperature`, `top_p`)

## Fine-Tuning Approach

The emotion classifier was fine-tuned on a custom JSON dataset containing user sentences and their associated labels.

Example:

```json
[
  {"text": "I feel very alone today", "label": "loneliness"},
  {"text": "I forgot my pills this morning", "label": "medication_issue"},
  {"text": "Help, I fell and I feel dizzy", "label": "health_concern"}
]
```

Labels used in the project:

```
loneliness, social_isolation, sadness, grief, anxiety, fear,
confusion, memory_loss, disorientation, frustration, helplessness,
boredom, fatigue, sleep_issue, health_concern, medication_issue,
appetite_loss, happiness, gratitude, neutral
```

## Prompt Design

The prompt sent to Mistral is structured to keep the assistant warm, short, and adapted to the user's clinical context. It includes:

- the assistant's role definition and the user's name
- strict rules (remember the user's name, 2-3 sentence responses, always finish sentences, warm tone, no medical advice)
- an enriched diagnostic block: emotion timeline, dominant emotion, drift score, structural risk state, and recent trend
- recent conversation history

This structure improves consistency, empathy, and safety in the generated responses.

## Safety Logic

A care-related system can't rely solely on a model's probabilistic output. CareAI therefore includes several rule-based layers:

- urgency keywords ("help me", "in pain", "hurts", "can't breathe", "i fell", "dizzy") force a reclassification to `health_concern` if the detected severity is too low
- contrast markers ("but", "however", "although"...) are analyzed to catch a real need hiding behind a reassuring phrase
- an explicitly expressed need ("i'm scared", "feel alone", "need help") is never overridden by a reassurance that precedes it
- behavioral escalation (repeated pain or worsening-related words) triggers an alert even without a critical classification
- two recent occurrences of loneliness, or a risk score above the critical threshold, automatically trigger an alert

This makes the architecture more interpretable and safer for high-stakes situations.

## Evaluation Scenarios

The prototype can be evaluated with realistic test cases such as:

- "I forgot my pills this morning."
- "I feel very alone these days."
- "Help, I fell and I'm dizzy."
- "I didn't sleep well, but I'm okay."
- "I'm fine, but I could use some company."

These scenarios help verify:

- classification accuracy
- response appropriateness
- correct memory and risk score updates
- correct alert behavior (triggered or not)

## Limitations

This project is a prototype and still has several limitations:

- emotional memory is stored locally in a plain JSON file, without encryption
- alerts are simulated (printed to console) rather than connected to a real messaging service
- the fine-tuning dataset is limited in size
- the system is not a medical device and should not be used as one

## Ethical Considerations

CareAI handles sensitive emotional and potentially health-related information. For this reason, it should be used with:

- explicit user consent
- privacy protection
- transparency about stored data
- clear limits on automation of alerts

The assistant is designed to support caregivers, not replace them.

## Future Improvements

- richer persistent memory (beyond local JSON)
- integration with a real, secure messaging service for alerts
- multilingual support
- caregiver dashboard
- larger fine-tuning dataset
- more robust evaluation metrics

## Author

Betül Celikoz

## Repository Structure

```
.
├── data/
├── models/
├── src/
├── config.yaml
├── README.md
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/your-username/careai.git
cd careai
pip install -r requirements.txt
```

## Run the Project

```bash
python main.py
```

## Disclaimer

CareAI is an academic prototype created for educational purposes. It is not intended to replace professional medical advice, diagnosis, or emergency services.
