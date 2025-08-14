# step4_word2vec.py
from pathlib import Path
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec

def ensure_nltk_resources():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

def preprocess_text(text):
    stop_words = set(stopwords.words("english"))
    tokens = word_tokenize(text.lower())
    tokens = [w for w in tokens if w.isalpha() and w not in stop_words]
    return tokens

def main():
    ensure_nltk_resources()

    # Load text from your input.txt
    text_path = Path("data/input.txt")
    if not text_path.exists():
        raise FileNotFoundError("input.txt not found in data/ folder.")
    text = text_path.read_text(encoding="utf-8", errors="ignore")

    # Preprocess and prepare sentences for Word2Vec
    tokens = preprocess_text(text)
    sentences = [tokens]  # Here we treat all tokens as one sentence for small example

    # Train Word2Vec model
    model = Word2Vec(sentences, vector_size=50, window=5, min_count=1, workers=4)

    # Save model
    model.save("outputs/word2vec.model")
    print("Word2Vec model saved to outputs/word2vec.model")

    # Check similar words
    word = "computer"
    if word in model.wv:
        print(f"Top 10 words similar to '{word}':")
        for similar_word, score in model.wv.most_similar(word, topn=10):
            print(f"{similar_word:15} {score:.4f}")
    else:
        print(f"Word '{word}' not found in vocabulary.")

if __name__ == "__main__":
    main()
