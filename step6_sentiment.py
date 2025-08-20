from textblob import TextBlob
from pathlib import Path

data_path = Path("data/input.txt")
text = data_path.read_text(encoding="utf-8")

blob = TextBlob(text)
sentiment = blob.sentiment

print("Sentiment Analysis Result")
print("-" * 40)
print(f"Polarity   : {sentiment.polarity:.3f}  (Range: -1 negative → +1 positive)")
print(f"Subjectivity: {sentiment.subjectivity:.3f}  (Range: 0 objective → 1 subjective)")

output_path = Path("outputs/sentiment.txt")
output_path.write_text(
    f"Polarity: {sentiment.polarity}\nSubjectivity: {sentiment.subjectivity}\n",
    encoding="utf-8"
)
print(f"Saved sentiment result -> {output_path}")
