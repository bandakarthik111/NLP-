# step3_stem_vs_lemma.py
import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import word_tokenize
from nltk.corpus import wordnet

def ensure_nltk_resources():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    try:
        nltk.data.find("corpora/omw-1.4")
    except LookupError:
        nltk.download("omw-1.4", quiet=True)

def main():
    ensure_nltk_resources()

    # Load text from your existing input.txt
    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    # Tokenize and pick unique words
    tokens = [t.lower() for t in word_tokenize(text) if t.isalpha()]
    unique_words = list(set(tokens))[:15]  # Pick first 15 unique words

    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    print(f"{'Word':15} {'Stemmed':15} {'Lemmatized':15}")
    print("-" * 45)
    for word in unique_words:
        stem = stemmer.stem(word)
        lemma = lemmatizer.lemmatize(word)
        print(f"{word:15} {stem:15} {lemma:15}")

if __name__ == "__main__":
    main()
