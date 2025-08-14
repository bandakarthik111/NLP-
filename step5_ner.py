import spacy
from pathlib import Path

# Load the English NLP model from spaCy
nlp = spacy.load("en_core_web_sm")

# Read the input text
data_path = Path("data/input.txt")
text = data_path.read_text(encoding="utf-8")

# Process the text
doc = nlp(text)

# Print named entities
print("Named Entities, Phrases, and Labels:")
print("-" * 40)
for ent in doc.ents:
    print(f"{ent.text:<25}  {ent.label_}")
