# step2_pos_tagging.py
import nltk
from nltk import word_tokenize, pos_tag

def ensure_nltk_resources():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("taggers/averaged_perceptron_tagger_eng")
    except LookupError:
        nltk.download("averaged_perceptron_tagger_eng", quiet=True)

def main():
    ensure_nltk_resources()

    # You can replace this with your own paragraph
    paragraph = """Natural Language Processing is a fascinating field.
    It allows computers to work with human languages in applications like
    chatbots, search engines, and translation systems."""

    # Tokenize
    tokens = word_tokenize(paragraph)

    # POS Tagging
    tagged_tokens = pos_tag(tokens)

    print("Word  →  POS Tag")
    print("-" * 25)
    for word, tag in tagged_tokens:
        print(f"{word:15} {tag}")

if __name__ == "__main__":
    main()
