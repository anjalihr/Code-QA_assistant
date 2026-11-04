import os
import config
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
print("model:", config.LLM_MODEL, "| key set:", bool(os.getenv("GROQ_API_KEY")))
print("available:", sorted(m.id for m in client.models.list().data))

r = client.chat.completions.create(
    model=config.LLM_MODEL,
    messages=[{"role": "user", "content": "Explain a JS closure in one sentence."}],
    max_tokens=1024,
)
print(r.choices[0].message)
print(r.usage)