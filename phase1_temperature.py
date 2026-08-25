import os 
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
PROMPT = 'Give me one interesting fact about octopuses. One sentence only.'

def ask(temperature:float) -> str:
    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=100,
        # thinking={"type": "disabled"}, 
        temperature = temperature,
        messages=[{"role": "user", "content": PROMPT}],
    )

    return response.content[0].text


print("=== Temp = 0 ===")
for i in range(3):
    print(f"{i + 1}. {ask(0)}")

print("\n=== Temp = 0 ===")
for i in range(3):
    print(f"{i + 1}. {ask(1)}")
