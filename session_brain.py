import json
import re
from typing import Any

import modal

APP_NAME = "ai-language-teacher-on-modal"
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
MINUTES = 60
HF_CACHE_PATH = "/root/.cache/huggingface"

app = modal.App(APP_NAME)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .uv_pip_install("vllm==0.11.2", "transformers==4.57.1", "huggingface-hub==0.36.0")
    .env(
        {
            "HF_HUB_CACHE": HF_CACHE_PATH,
            "HF_XET_HIGH_PERFORMANCE": "1",
            "VLLM_SERVER_DEV_MODE": "1",
            "TORCH_CPP_LOG_LEVEL": "FATAL",
        }
    )
)

hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

LANGUAGE_LABELS = {
    "ja": "Japanese",
    "ko": "Korean",
    "zh": "Chinese",
    "es": "Spanish",
    "fr": "French",
}

_LLM = None
_TOKENIZER = None


def _get_llm():
    global _LLM, _TOKENIZER
    if _LLM is None:
        from transformers import AutoTokenizer
        from vllm import LLM

        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
        _LLM = LLM(
            model=MODEL_NAME,
            trust_remote_code=True,
            max_model_len=4096,
            gpu_memory_utilization=0.88,
        )
    return _LLM, _TOKENIZER


def _system_prompt() -> str:
    return (
        "You create adaptive language-learning session plans for a realtime avatar tutor. "
        "Return only valid JSON. Do not include markdown. Keep avatar speech short and natural. "
        "The learner is likely a child or beginner, so stay encouraging and safe."
    )


def _user_prompt(payload: dict[str, Any]) -> str:
    language = LANGUAGE_LABELS.get(payload.get("languageCode"), "Japanese")
    mode = payload.get("mode", "lesson")
    level = payload.get("learnerLevel", "beginner")
    profile = payload.get("learnerProfile") or {}

    mode_rules = {
        "lesson": (
            "Create a guided lesson with simple explanations, repeat-after-me moments, "
            "and three to five target phrases."
        ),
        "quiz": (
            "Create a short adaptive quiz. Include three multiple-choice questions with "
            "plausible distractors, hints, praise, and correction text."
        ),
        "freetalk": (
            "Create open-ended conversation practice. Use mostly the target language, "
            "but allow English support when the learner is stuck. Include suggested follow-up questions."
        ),
    }

    schema = {
        "mode": mode,
        "topicLabel": "short topic label",
        "personality": "Runway avatar personality and tutoring policy",
        "startScript": "first thing the avatar says aloud",
        "targetPhrases": ["phrase 1", "phrase 2", "phrase 3"],
        "suggestedQuestions": ["question 1", "question 2"],
        "quizQuestions": [
            {
                "id": "q1",
                "question": "question text",
                "answers": ["A", "B", "C", "D"],
                "correctAnswer": "A",
                "hint": "short hint",
                "praise": "short praise",
                "correction": "short correction",
            }
        ],
        "difficultyNotes": "one sentence",
        "profileUpdates": {
            "favoriteTopics": [],
            "weakPhrases": [],
            "recentMistakes": [],
            "completedTopics": [],
            "lastSessionSummary": "",
        },
    }

    return json.dumps(
        {
            "task": "Generate one session brain JSON object for the avatar tutor.",
            "language": language,
            "avatarName": payload.get("avatarName", "Teacher"),
            "mode": mode,
            "learnerLevel": level,
            "topicId": payload.get("topicId"),
            "learnerProfile": profile,
            "modeRules": mode_rules.get(mode, mode_rules["lesson"]),
            "constraints": [
                "personality must be directly usable as Runway realtime avatar instructions",
                "startScript must be spoken by the avatar and fit in two short sentences",
                "quizQuestions must be empty unless mode is quiz",
                "for beginner level, keep target-language phrases very short",
                "for freetalk, preserve immersion as a flexible target-language policy",
            ],
            "jsonSchemaExample": schema,
        },
        ensure_ascii=False,
    )


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _fallback(payload: dict[str, Any]) -> dict[str, Any]:
    language = LANGUAGE_LABELS.get(payload.get("languageCode"), "Japanese")
    mode = payload.get("mode", "lesson")
    topic = "daily conversation" if mode == "freetalk" else "starter phrases"
    quiz = [
        {
            "id": "fallback-1",
            "question": f"What is a simple greeting in {language}?",
            "answers": ["Hello", "Book", "Water", "Cat"],
            "correctAnswer": "Hello",
            "hint": "It is something you say when you meet someone.",
            "praise": "Yes. That is a greeting.",
            "correction": "Nice try. The greeting answer is Hello.",
        }
    ]
    return {
        "mode": mode,
        "topicLabel": topic,
        "personality": (
            f"You are a warm {language} tutor. Keep replies short, encouraging, "
            "and appropriate for the learner level."
        ),
        "startScript": f"Hi, I'm {payload.get('avatarName', 'your tutor')}. Let's practice {language}.",
        "targetPhrases": [],
        "suggestedQuestions": ["What do you like?", "Can you say one more sentence?"],
        "quizQuestions": quiz if mode == "quiz" else [],
        "difficultyNotes": "Fallback generated by Modal function.",
        "profileUpdates": {},
    }


@app.function(
    image=image,
    gpu="A10G",
    timeout=10 * MINUTES,
    scaledown_window=10 * MINUTES,
    volumes={HF_CACHE_PATH: hf_cache},
)
def generate_session_brain(payload: dict[str, Any]) -> dict[str, Any]:
    from vllm import SamplingParams

    llm, tokenizer = _get_llm()
    messages = [
        {"role": "system", "content": _system_prompt()},
        {"role": "user", "content": _user_prompt(payload)},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    sampling = SamplingParams(
        temperature=0.35,
        top_p=0.9,
        max_tokens=1400,
        stop=["<|im_end|>", "<|endoftext|>"],
    )
    output = llm.generate([prompt], sampling)[0].outputs[0].text

    try:
        return _extract_json(output)
    except Exception:
        return _fallback(payload)


@app.local_entrypoint()
def main(mode: str = "lesson"):
    sample = {
        "languageCode": "ja",
        "avatarName": "Mika",
        "mode": mode,
        "topicId": "greetings",
        "learnerLevel": "beginner",
        "learnerProfile": {
            "favoriteTopics": ["food"],
            "weakPhrases": ["arigato"],
            "recentMistakes": [],
            "completedTopics": [],
            "lastSessionSummary": "",
        },
    }
    print(json.dumps(generate_session_brain.remote(sample), ensure_ascii=False, indent=2))
