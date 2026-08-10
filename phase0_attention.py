import numpy as np

np.random.seed(0)

tokens = ["The", "cat", "sat"]
d_model = 4 

X = np.random.randn(len(tokens), d_model)


d_k = 4
W_query = np.random.randn(d_model, d_k)
# print(W_query)
W_key = np.random.randn(d_model, d_k)
W_value = np.random.randn(d_model, d_k)


Q = X @ W_query
K = X @ W_key
V = X @ W_value

scores = Q @ K.T # T -> transpose, it flips table so rows become columns becomes rows.

scores = scores / np.sqrt(d_k)

def softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True)) # Subtract max, avoids overflow 
    return e / np.sum(e, axis = -1, keepdims=True)


attention_weights = softmax(scores)
output = attention_weights @ V

print("Attention weights(each row sums to 1):")
print(np.round(attention_weights, 3))

print()

for i, tok in enumerate(tokens):
    row = {tokens[j]: round(float(attention_weights[i, j]), 3) for j in range(len(tokens))}
    print(f"'{tok}' attends to: {row}")



print("\nOutput shape:", output.shape, "— same shape as input, but each token's")
print("vector now blends in context from all the other tokens.")