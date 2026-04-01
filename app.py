from google import genai
from config import GEMINI_API_KEY
from query import search_resume

# ✅ Create client (NEW WAY)
client = genai.Client(api_key=GEMINI_API_KEY)

print("💬 Resume Chatbot Started (type 'exit' to quit)")

while True:
    user_query = input("You: ")

    if user_query.lower() == "exit":
        break

    context = search_resume(user_query)

    prompt = f"""
Answer only from this resume:

{context}

Question: {user_query}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    print("Bot:", response.text)