import os
import pickle
import fitz
from sentence_transformers import SentenceTransformer
from pdf2image import convert_from_path
import pytesseract

# Set path to Tesseract OCR
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

notes_folder = "../data/notes/"
embedding_file = "../models/note_embeddings.pkl"

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

notes = []
note_names = []

for file in os.listdir(notes_folder):
    if file.endswith(".pdf"):
        path = os.path.join(notes_folder, file)
        doc_text = ""

        # Try to extract text normally
        doc = fitz.open(path)
        for page in doc:
            page_text = page.get_text()
            doc_text += page_text

        # If no text extracted, use OCR
        if len(doc_text.strip()) == 0:
            print(f"Performing OCR on {file}...")
            images = convert_from_path(path)
            for img in images:
                doc_text += pytesseract.image_to_string(img)

        notes.append(doc_text)
        note_names.append(file)

# Create embeddings
embeddings = model.encode(notes)

# Save embeddings
os.makedirs("../models", exist_ok=True)
with open(embedding_file, "wb") as f:
    pickle.dump({"notes": notes, "names": note_names, "embeddings": embeddings}, f)

print("PDF embeddings (including scanned OCR) created and saved!")
