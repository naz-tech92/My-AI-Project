from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

# Load embeddings
with open("../models/note_embeddings.pkl", "rb") as f:
    data = pickle.load(f)

notes = data["notes"]
note_names = data["names"]
embeddings = data["embeddings"]

model = SentenceTransformer('all-MiniLM-L6-v2')

def ask_question(question, top_k=1):
    q_emb = model.encode([question])
    sims = cosine_similarity(q_emb, embeddings)[0]
    top_indices = sims.argsort()[-top_k:][::-1]
    return [(note_names[i], notes[i], sims[i]) for i in top_indices]

while True:
    q = input("Ask a question (or 'exit'): ")
    if q.lower() == "exit": break
    answers = ask_question(q)
    for name, note, score in answers:
        print(f"\n--- From {name} (score: {score:.2f}) ---")
        print(note[:500] + "...\n")
