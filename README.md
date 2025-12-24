# Day 1 - Assignment 1

## What the script does

- Asks for a prompt in the terminal.
- Uses **two models**:
  - OpenAI – paid / hosted.
  - HuggingFace – open-source.
- Runs both models with **3 temperature values**: `0.2`, `0.7`, `1.0`.
- Saves all outputs into a JSON file called `results.json`.

## OpenAI key

Set this in a `.env` file:

OPENAI_API_KEY=sk-xxxxxxxx