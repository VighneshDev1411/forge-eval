from sentence_transformers import SentenceTransformer
from numpy import dot 
from numpy.linalg import norm # normalize 

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The cat sat on the mat.",
    "A feline rested on the rug.",
    "The stock market crashed today"
]

# Encode turns each sentence into ONE dense vector (384 numbers for this model)
embeddings = model.encode(sentences)

def cosine_similarity(a, b) -> float:
    # Measure the angle between them, ignoring magnitude. 
    return dot(a, b) / (norm(a) * norm(b))

print(f"Embedding shape per sentence: {embeddings[0].shape}")

# Compare every pair of sentences 
for i in range(len(sentences)):
    for j in range(i+1, len(sentences)):
        sim = cosine_similarity(embeddings[i], embeddings[j])
        print(f"\n'{sentences[i]}'\nvs\n'{sentences[j]}'\ncosine similarity: {sim:.4f}")


