import json
import os
import urllib.request
from dotenv import load_dotenv

# Load GEMINI_API_KEY from .env into os.environ
load_dotenv()

MODEL = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")
PROMPT = "What is a transformers? how does it different from CNN? give me a simple example"


def call_with_sdk():
    from google import genai
    from google.genai import types

    # Automatically reads GEMINI_API_KEY from the environment
    client = genai.Client()
    response = client.models.generate_content(
        model=MODEL,
        contents=PROMPT,
        config=types.GenerateContentConfig(max_output_tokens=256),
    )
    print(f"SDK response: {response.text.strip()}")
    usage = response.usage_metadata
    print(f"Tokens used: {usage.prompt_token_count} in, {usage.candidates_token_count} out")


def call_raw_http():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY in your .env file first")
        return

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    body = json.dumps({
        "contents": [{"parts": [{"text": PROMPT}]}],
        "generationConfig": {"maxOutputTokens": 256},
    }).encode("utf-8")

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        text = result["candidates"][0]["content"]["parts"][0]["text"].strip()
        usage = result["usageMetadata"]
        print(f"Raw HTTP response: {text}")
        print(f"Tokens used: {usage['promptTokenCount']} in, {usage['candidatesTokenCount']} out")


if __name__ == "__main__":
    print("=== Gemini API Calls ===\n")
    print("1. Using the Google GenAI SDK:")
    call_with_sdk()
    print("\n2. Using raw HTTP (urllib):")
    call_raw_http()