import tiktoken

encoding = tiktoken.get_encoding("cl100k_base")

def explore(text:str) -> None:
    token_ids = encoding.encode(text)

    tokens = [encoding.decode([tid]) for tid in token_ids]

    print(f"\nText: {text!r}")
    print(f"  characters   : {len(text)}")
    print(f"  words (rough): {len(text.split())}")
    print(f"  tokens       : {len(token_ids)}")
    print(f"  token pieces : {tokens}")
    print(f"  token ids    : {token_ids}")


if __name__ == "__main__":
    explore("Hello world")
    explore("unbelievable")
    explore("strawberry")
    explore("supercalifragilisticexpialidocious")
    explore("क्या हाल है")   # non-English script — watch token count vs character count