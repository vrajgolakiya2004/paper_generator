import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("GROQ_API_KEY")
print("Loaded API key:", key[:8] + "..." if key else "❌s Not found")

client = Groq(api_key=key)

try:
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": "Generate 2 short Chemistry MCQ questions with 4 options (A)-(D) and answers labeled (Answer: X)."}
        ],
        temperature=0.4,
    )
    text = response.choices[0].message.content.strip()
    print("✅ Response from Groq:\n", text)
except Exception as e:
    print("❌ Groq API error:", e)
