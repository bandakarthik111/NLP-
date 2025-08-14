# step1_freq_analysis.py
from pathlib import Path
import nltk
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk import FreqDist, word_tokenize

def ensure_nltk_resources():
    # Download quietly if missing
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

def load_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}. Create it and add some text.")
    return path.read_text(encoding="utf-8", errors="ignore")

def preprocess_tokens(text: str):
    # tokenize
    tokens = word_tokenize(text)
    # keep only alphabetic tokens & lowercase
    tokens = [t.lower() for t in tokens if t.isalpha()]
    # remove stopwords
    stop = set(stopwords.words("english"))
    clean = [t for t in tokens if t not in stop]
    return clean

def main():
    ensure_nltk_resources()

    data_path = Path("data/input.txt")
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    text = load_text(data_path)
    clean_tokens = preprocess_tokens(text)

    # frequency distribution
    freq = FreqDist(clean_tokens)
    top20 = freq.most_common(20)

    # print top 20 in console
    print("Top 20 most common (word, count):")
    for w, c in top20:
        print(f"{w:>15} : {c}")

    # save CSV
    csv_path = out_dir / "top20_freq.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("word,count\n")
        for w, c in top20:
            f.write(f"{w},{c}\n")
    print(f"\nSaved CSV -> {csv_path}")

    # plot bar chart
    words = [w for w, _ in top20]
    counts = [c for _, c in top20]

    plt.figure(figsize=(10, 5))
    plt.bar(words, counts)                 # (no specific colors as required)
    plt.title("Top 20 Word Frequencies (Stopwords Removed)")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    png_path = out_dir / "top20_freq.png"
    plt.savefig(png_path, dpi=150)
    plt.close()
    print(f"Saved chart -> {png_path}")

if __name__ == "__main__":
    main()
