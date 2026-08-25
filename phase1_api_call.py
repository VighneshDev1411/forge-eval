import os
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

client = Anthropic(api_key=os.environ['ANTHROPIC_API_KEY'])

response = client.messages.create(
    model='claude-opus-5',
    max_tokens=200,

    thinking={"type": "disabled"},
    system="You are a concise statement. Answer in 2 sentences or fewer.",
    messages=[
        {"role": 'user', 'content': 'Why do transformer use attention instead of recurrence ? '}
    ]
)

print("--Reply text--")
print(response.content[0].text)

print('\n--- Stop reason ---')
print(response.stop_reason)

# What you're actually billed for 

print("\n--- Token usage ---")
print(f"input_tokens:  {response.usage.input_tokens}")
print(f"output_tokens: {response.usage.output_tokens}")
