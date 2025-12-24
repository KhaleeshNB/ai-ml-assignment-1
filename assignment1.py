import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from transformers import pipeline

load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_KEY:
    print("no api key")
    exit(1)

user_prompt = input("Enter your prompt: ").strip()
if not user_prompt:
    print("no prompt given")
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(
            [{"error": "no prompt entered by user"}],
            f,
            indent=2,
            ensure_ascii=False,
        )
    exit(1)

openai_client = OpenAI(api_key=OPENAI_KEY)
hf_generator = pipeline("text-generation", model="gpt2")

temperatures = [0.2, 0.7, 1.0]
all_results = []

for temp in temperatures:
    try:
        oai_resp = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": user_prompt}],
            temperature=temp,
            max_tokens=80
        )
        oai_text = oai_resp.choices[0].message.content.strip()
    except Exception as e:
        oai_text = f"OpenAI error: {e}"
        print("OpenAI failed")


    try:
        hf_resp = hf_generator(
            user_prompt,
            max_new_tokens=60,
            temperature=temp,
            do_sample=True,
            pad_token_id=50256
        )
        full_text = hf_resp[0]["generated_text"]
        hf_text = full_text[len(user_prompt):].strip()
    except Exception as e:
        hf_text = f"HF error: {e}"
        print("HF failed")

    all_results.append(
        {
            "prompt": user_prompt,
            "temperature": temp,
            "open_ai": oai_text,
            "hugging_face": hf_text,
        }
    )

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
    print("saved json")
