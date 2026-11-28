
from pathlib import Path
import re


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================
# This file stores the main configuration settings used
# throughout the classification project.
#
# Keeping these settings in one place makes it easier to
# modify paths, models, and categories without having to
# search through multiple Python files.
# =====================================================

# Define the main project directories.
# DATA_FOLDER contains the original CSV datasets.
# RESULTS_FOLDER stores all generated experiment results.

DATA_FOLDER = Path("data")
RESULTS_FOLDER = Path("results")


# =====================================================
# 2. OLLAMA CONFIGURATION
# =====================================================
# Define the local Ollama API endpoint used to communicate
# with the language models running on the local machine.
# =====================================================

OLLAMA_URL = "http://localhost:11434/api/generate"


# =====================================================
# 3. MODELS TO EVALUATE
# =====================================================
# Specify which language models will participate in the
# classification experiments.
#
# Every selected model will be evaluated on each dataset.
# =====================================================

MODELS = [
    "qwen3:8b",
    "llama3.1:8b",
    "mistral:7b",
    "gemma4:12b",
    "phi4:latest",
]


# =====================================================
# 4. ALLOWED CLASSIFICATION CATEGORIES
# =====================================================
# These are the eight predefined categories used for
# document classification and subsequent model evaluation.
#
# The model must assign exactly one of these categories
# to each document.
# =====================================================

categories = [
    "Hardware",
    "HR Support",
    "Access",
    "Miscellaneous",
    "Storage",
    "Purchase",
    "Internal Project",
    "Administrative rights"
]


# =====================================================
# 5. CLASSIFICATION PROMPT
# =====================================================
# This prompt provides the language model with the
# classification instructions and category definitions.
#
# The {document} placeholder is replaced with the actual
# document text when a classification request is created.
#
# The same prompt is used for every model to ensure that
# all models receive identical classification instructions.
# =====================================================

prompt_template = """
You are a legal document analyst with expertise in technical categorization.

Classify the following document excerpt into exactly one of these 8 categories:

Categories:
- Hardware: Issues related to physical devices, computers, servers, networking equipment
- HR Support: Employee-related matters, timecards, leaves, benefits
- Access: Login issues, permissions, account management
- Miscellaneous: General or uncategorized technical issues
- Storage: File storage, cloud storage, data management
- Purchase: Procurement, orders, purchasing processes
- Internal Project: Company-specific initiatives, internal development projects
- Administrative rights: System privileges, admin access, permissions escalation

Respond ONLY with the category name from the list above. Do not include any other text.

Document: {document}
Category:
"""