
import requests

from .config import (
    OLLAMA_URL,
    prompt_template,
    categories
)


# =====================================================
# 1. DOCUMENT CLASSIFICATION USING OLLAMA
# =====================================================
# This file handles communication between the classification
# program and the locally running Ollama language models.
#
# The document is inserted into the classification prompt,
# submitted to the selected model, and the response is
# checked against the predefined classification categories.
# =====================================================


def classify_document(model, document):
    """
    Classify a document using the specified Ollama model.

    Args:
        model (str): Name of the Ollama model.
        document (str): Document text to classify.

    Returns:
        str: Predicted category, "Invalid", or "Error".
    """

    # Insert the document text into the predefined prompt.
    prompt = prompt_template.format(document=document)

    try:

        # Send the classification request to the local Ollama API.
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "think": False,
                "keep_alive": "0",
                "options": {
                    "temperature": 0,
                    "seed": 42,
                    "num_predict": 20
                }
            },
            timeout=300
        )

        # Raise an exception if the API request was unsuccessful.
        response.raise_for_status()

        # Extract the model-generated response and remove
        # unnecessary whitespace.
        answer = response.json()["response"].strip()

        # -------------------------------------------------
        # 2. VALIDATE MODEL RESPONSE
        # -------------------------------------------------

        # First, check whether the response exactly matches
        # one of the eight predefined classification categories.
        for category in categories:

            if answer.lower() == category.lower():
                return category

        # If the model includes additional text, check whether
        # exactly one predefined category appears in its response.
        normalized_answer = answer.lower()

        matches = [
            category for category in categories
            if category.lower() in normalized_answer
        ]

        # Accept the prediction only if one category is identified.
        if len(matches) == 1:
            return matches[0]

        # Return Invalid if the response does not contain exactly
        # one identifiable classification category.
        return "Invalid"

    except requests.exceptions.RequestException as e:

        # Handle connection problems and unsuccessful API requests.
        print(f"\nOllama connection/API error: {e}")
        return "Error"

    except (KeyError, ValueError) as e:

        # Handle missing response fields or invalid JSON responses.
        print(f"\nInvalid Ollama response: {e}")
        return "Error"
