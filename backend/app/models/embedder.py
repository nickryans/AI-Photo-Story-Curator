import os
from PIL import Image
import torch
from torchvision import transforms
from transformers import CLIPProcessor, CLIPModel
import pickle

# Initialize CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Get project root directory (assumed to be one level up from models folder)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # this is the models folder
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# Folder containing images (relative to project root)
IMAGE_FOLDER = os.path.join(PROJECT_ROOT, "images")  # adjust path as needed

# Always save embeddings inside the models folder
EMBEDDINGS_FILE = os.path.join(BASE_DIR, "image_embeddings.pkl")

# Function to compute embeddings
def compute_embeddings(image_folder):
    embeddings = {}
    for filename in os.listdir(image_folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(image_folder, filename)
            image = Image.open(image_path).convert("RGB")
            inputs = processor(images=image, return_tensors="pt").to(device)
            with torch.no_grad():
                emb = model.get_image_features(**inputs)
            embeddings[filename] = emb.cpu().numpy()
            print(f"Processed {filename}")
    return embeddings

# Run and save embeddings
if __name__ == "__main__":
    embs = compute_embeddings(IMAGE_FOLDER)
    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(embs, f)
    print(f"Saved embeddings for {len(embs)} images to {EMBEDDINGS_FILE}")