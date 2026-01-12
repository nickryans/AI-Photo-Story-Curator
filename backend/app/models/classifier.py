from transformers import CLIPProcessor, CLIPModel
import torch
import numpy as np

# Categories
CATEGORIES = ["Solo", "Friends", "Travel", "Nature", "Events", "Recap"]

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def classify_story(embeddings, story_photos, categories=None):
    """
    Classify a story into one of the predefined categories.
    
    Args:
        embeddings (dict): {filename: vector}
        story_photos (list): list of filenames in this story
        categories (list, optional): list of category names. Defaults to None.
    
    Returns:
        str: category name
    """
    if categories is None:
        categories = CATEGORIES

    # Compute average embedding of the story
    story_vecs = [embeddings[f] for f in story_photos]
    story_avg = np.mean(np.vstack(story_vecs), axis=0)

    # Prepare text inputs
    text_inputs = processor(text=categories, return_tensors="pt", padding=True).to(device)
    text_features = model.get_text_features(**text_inputs)
    text_features /= text_features.norm(dim=-1, keepdim=True)

    # Convert story vector to torch tensor and normalize
    story_tensor = torch.tensor(story_avg).unsqueeze(0).to(device)
    story_tensor /= story_tensor.norm(dim=-1, keepdim=True)

    # Compute cosine similarity
    sims = (story_tensor @ text_features.T).squeeze(0)
    best_idx = sims.argmax().item()
    return categories[best_idx]

# Test run
if __name__ == "__main__":
    import pickle
    with open("image_embeddings.pkl", "rb") as f:
        embs = pickle.load(f)

    # Example: classify story 0 with default categories
    story_photos = ["img1.jpg", "img2.jpg"]  # replace with actual filenames
    category = classify_story(embs, story_photos)
    print("Story category (default categories):", category)

    # Example: classify story 0 with dynamic categories
    dynamic_categories = ["Adventure", "Family", "Work", "Holiday"]
    category_dynamic = classify_story(embs, story_photos, categories=dynamic_categories)
    print("Story category (dynamic categories):", category_dynamic)