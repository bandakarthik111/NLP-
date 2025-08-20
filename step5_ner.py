import spacy
from pathlib import Path

nlp = spacy.load("en_core_web_sm")

data_path = Path("data/input.txt")
text = data_path.read_text(encoding="utf-8")

doc = nlp(text)

print("Named Entities, Phrases, and Labels:")
print("-" * 40)
for ent in doc.ents:
    print(f"{ent.text:<25}  {ent.label_}")
