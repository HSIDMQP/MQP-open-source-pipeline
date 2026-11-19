
import requests
import pandas as pd

# =========================================
# CONFIGURATION
# =========================================

OLLAMA_URL = "http://localhost:11434/api/generate"

MODELS = [
    "qwen3:8b",
    "llama3.1:8b",
    "mistral:7b",
    "phi4:latest",
    "deepseek-r1:8b",
    "gemma4:12b"
]

PROMPT = """
Classify this document into exactly one category:

Hardware
HR Support
Access
Miscellaneous
Storage
Purchase
Internal Project
Administrative rights

Document:
My computer cannot connect to the company network.

Return only the category name.
Do not explain your answer.
"""

OUTPUT_FILE = "model_thinking_results.csv"


# =========================================
# TEST MODELS
# =========================================

results = []

for model in MODELS:

    print(f"Testing {model}...")

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": PROMPT,
                "stream": False,
                "think": False,
                "keep_alive": "0",
                "options": {
                    "temperature": 0,
                    "seed": 42,
                    "num_predict": 200
                }
            },
            timeout=600
        )

        response.raise_for_status()

        result = response.json()

        thinking = result.get("thinking", "")
        answer = result.get("response", "")

        # Detect thinking
        if (
            thinking.strip()
            or "<think>" in answer.lower()
            or "</think>" in answer.lower()
        ):
            thinking_detected = "Yes"
        else:
            thinking_detected = "No"

        results.append({
            "Model": model,
            "Thinking Detected": thinking_detected,
            "Thinking Field": thinking,
            "Response": answer,
            "Done Reason": result.get("done_reason", ""),
            "Total Duration (seconds)": round(
                result.get("total_duration", 0) / 1_000_000_000, 2
            ),
            "Prompt Tokens": result.get("prompt_eval_count", 0),
            "Generated Tokens": result.get("eval_count", 0),
            "Status": "Success"
        })

    except Exception as e:

        results.append({
            "Model": model,
            "Thinking Detected": "Unknown",
            "Thinking Field": "",
            "Response": "",
            "Done Reason": "",
            "Total Duration (seconds)": "",
            "Prompt Tokens": "",
            "Generated Tokens": "",
            "Status": str(e)
        })


# =========================================
# SAVE CSV
# =========================================

df = pd.DataFrame(results)

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\nAll model tests completed.")
print(f"Results saved to: {OUTPUT_FILE}")
