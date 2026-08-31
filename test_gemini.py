from google import genai

MODEL_NAME = "gemini-3.5-flash-lite"

client = genai.Client()

response = client.models.generate_content(
    model=MODEL_NAME,
    contents="Say hello in one short sentence."
)

print("Gemini response:")
print(response.text)