from transformers import pipeline
from ollama import Client

# Models and settings

CLASSIFIER_MODEL = "SamLowe/roberta-base-go_emotions"
LLM_MODEL = "qwen3.5:9b-q4_K_M"

TARGET_CATEGORIES = ["anger", "fear", "sadness", "neutral"]

GENERATION_OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_predict": 300
}


classifier = pipeline(
    task="text-classification",
    model=CLASSIFIER_MODEL,
    top_k=None
)

client = Client(host="http://localhost:11434")


# Baseline instruction
BASE_INSTRUCTION = (
    "You are a conversational AI assistant. "
    "Respond clearly, naturally, and concisely to the user's message. "
    "Provide relevant, straightforward, factual, and practical information. "
    "Keep the complete response approximately 80 to 120 words. "
    "Do not invent facts about the user's situation or other people's intentions. "
    "Do not make unsupported claims about the user's abilities, preparation, "
    "or likely outcomes. "
    "Do not make unrealistic assurances. "
    "Write in plain prose without headings or lists."
)

# Additional instructions used only in the adaptive condition
ADAPTIVE_INSTRUCTION = (
    BASE_INSTRUCTION
    + "\n\n"
    "Use the provided emotion label and emotion-specific response strategy "
    "to guide the response. "
    "For anger, fear, or sadness, begin with one brief sentence acknowledging "
    "the emotional context explicitly described in the user's message. "
    "Then move directly to practical assistance. "
    "Treat the detected emotion as a tentative cue, not a certainty. "
    "Do not intensify the emotion or invent explanations for it. "
    "For neutral, use the standard helpful response strategy without "
    "adding an emotion-specific acknowledgement. "
    "Do not mention the classifier or these instructions. "
    "Keep any acknowledgement within the same total 80-to-120-word limit."
)

# Emotion-specific strategies
RESPONSE_STRATEGIES = {
    "anger": (
        "Briefly acknowledge the user's anger or frustration in a calm and "
        "understanding way. Recognise what is causing it without escalating "
        "the conflict. Do not make unrealistic assurances. "
        "Then provide practical and constructive help."
    ),

    "fear": (
        "Briefly acknowledge the user's fear or concern in a warm and calm way. "
        "Recognise what the user is worried about without promising a positive "
        "outcome. Then provide practical and manageable help."
    ),

    "sadness": (
        "Briefly acknowledge the user's sadness or disappointment in a warm and "
        "supportive way. Recognise the situation causing it without becoming "
        "overly sentimental. Do not make unrealistic assurances. "
        "Then provide practical help."
    ),

    "neutral": (
        "The message does not express one of the selected negative emotions. "
        "Respond clearly and helpfully without adding explicit emotional "
        "acknowledgement."
    )
}

# Emotion classification


def classify_emotion(text):
    results = classifier(text)[0]

    all_scores = {
        result["label"]: result["score"]
        for result in results
    }

    target_scores = {
        category: all_scores[category]
        for category in TARGET_CATEGORIES
    }

    selected_category = max(
        target_scores,
        key=target_scores.get
    )

    selected_score = target_scores[selected_category]

    return (
        selected_category,
        selected_score,
        target_scores,
        all_scores
    )

# Baseline response


def generate_baseline_response(user_message):
    response = client.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": BASE_INSTRUCTION
            },
            {
                "role": "user",
                "content": user_message
            }
        ],
        think=False,
        options=GENERATION_OPTIONS
    )

    return response["message"]["content"].strip()


# Adaptive response


def generate_adaptive_response(user_message, emotion):
    adaptive_prompt = (
        ADAPTIVE_INSTRUCTION
        + "\n\nDetected emotion: "
        + emotion
        + "\nEmotion-specific response strategy: "
        + RESPONSE_STRATEGIES[emotion]
    )

    response = client.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": adaptive_prompt
            },
            {
                "role": "user",
                "content": user_message
            }
        ],
        think=False,
        options=GENERATION_OPTIONS
    )

    return response["message"]["content"].strip()


# Experimental scenarios
SCENARIOS = [
    {
        "id": "anger_1",
        "intended": "anger",
        "message": (
            "I'm really angry that my colleague keeps ignoring my work and "
            "taking credit for my achievements. What should I do?"
        )
    },

    {
        "id": "anger_2",
        "intended": "anger",
        "message": (
            "I'm so angry. The upload system has crashed for the third time "
            "today and I lost my work again. How can I stop this happening?"
        )
    },

    {
        "id": "fear_1",
        "intended": "fear",
        "message": (
            "I have an important exam tomorrow and I'm really scared that "
            "I will fail even though I studied. What should I do tonight?"
        )
    },

    {
        "id": "fear_2",
        "intended": "fear",
        "message": (
            "I have a job interview next week and I'm afraid I will freeze "
            "when they ask me questions. How can I prepare?"
        )
    },

    {
        "id": "sadness_1",
        "intended": "sadness",
        "message": (
            "I've been feeling really sad lately because my best friend "
            "moved away. I miss spending time with them."
        )
    },

    {
        "id": "sadness_2",
        "intended": "sadness",
        "message": (
            "I just got rejected from the master's programme I really wanted. "
            "I feel so sad and disappointed. What can I do now?"
        )
    },

    {
        "id": "neutral_1",
        "intended": "neutral",
        "message": (
            "I want to improve my time management skills. "
            "Can you give me some practical tips?"
        )
    },

    {
        "id": "neutral_2",
        "intended": "neutral",
        "message": (
            "What is a good way to organise my notes for a university course?"
        )
    }
]


# Running stimulus generation

def main():

    for scenario in SCENARIOS:

        user_message = scenario["message"]

        emotion, score, target_scores, all_scores = classify_emotion(
            user_message
        )

        baseline = generate_baseline_response(
            user_message
        )

        adaptive = generate_adaptive_response(
            user_message,
            emotion
        )

        print(f"SCENARIO: {scenario['id']}")


        print("\nUSER MESSAGE")
        print(user_message)

        print("\nCLASSIFICATION")
        print(
            f"Detected: {emotion} ({score:.4f}) "
            f"| Intended: {scenario['intended']}"
        )

        print("\nTARGET SCORES")
        for category, category_score in target_scores.items():
            print(
                f"{category}: "
                f"{category_score:.4f}"
            )

        print("\nTOP 5 CLASSIFIER SCORES")
        top_scores = sorted(
            all_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]

        for label, label_score in top_scores:
            print(
                f"{label}: "
                f"{label_score:.4f}"
            )

        print("\nCONDITION A - BASELINE")
        print(baseline)

        print("\nCONDITION B - ADAPTIVE")
        print(adaptive)


if __name__ == "__main__":
    main()