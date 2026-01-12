import os
import sys
import json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embedder import compute_embeddings
from grouper import group_photos
from classifier import classify_story
from captions import generate_caption



# Use environment variable for images directory, fallback to default relative path
DEFAULT_IMAGES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'app', 'images')
IMAGES_DIR = os.getenv('IMAGES_DIR', DEFAULT_IMAGES_DIR)

DYNAMIC_CATEGORIES = ["Adventure", "Family", "Track", "Work", "Holiday"]  # Replace with actual dynamic categories

def main():
    # Check if images directory exists
    if not os.path.exists(IMAGES_DIR):
        print(f"Error: Images directory '{IMAGES_DIR}' does not exist.")
        sys.exit(1)

    # List images with allowed extensions
    allowed_extensions = {'.jpg', '.jpeg', '.png'}
    images = [f for f in os.listdir(IMAGES_DIR) if os.path.isfile(os.path.join(IMAGES_DIR, f)) and os.path.splitext(f)[1].lower() in allowed_extensions]
    if not images:
        print(f"Error: No images found in '{IMAGES_DIR}'.")
        sys.exit(1)

    # Compute embeddings
    try:
        embeddings = compute_embeddings(IMAGES_DIR)
    except Exception as e:
        print(f"Error computing embeddings: {e}")
        sys.exit(1)

    # Group photos into stories
    try:
        stories = group_photos(embeddings)
    except Exception as e:
        print(f"Error grouping photos into stories: {e}")
        sys.exit(1)

    if not stories:
        print("No stories were formed from the images.")
        sys.exit(0)

    # Adjust story IDs: assign "Story 0" to -1 cluster images, then assign sequential IDs starting from 1 to other clusters
    adjusted_stories = {}
    other_cluster_ids = sorted([cid for cid in stories.keys() if cid != -1])
    # Assign Story 0 to -1 cluster images
    if -1 in stories:
        adjusted_stories["Story 0"] = stories[-1]
    else:
        adjusted_stories["Story 0"] = []

    # Assign sequential story IDs starting from 1
    for idx, cid in enumerate(other_cluster_ids, start=1):
        adjusted_stories[f"Story {idx}"] = stories[cid]

    # Ensure all images are included, including those in the -1 cluster and any missing
    all_photos_in_stories = set()
    for photo_list in adjusted_stories.values():
        all_photos_in_stories.update(photo_list)
    missing_photos = set(images) - all_photos_in_stories
    if missing_photos:
        adjusted_stories["Story 0"].extend(list(missing_photos))

    # Prepare results dictionary for JSON output
    results = {}

    # Process each story: classify with default and dynamic categories and generate caption
    for story_id, photo_list in adjusted_stories.items():
        try:
            category_default = classify_story(embeddings, photo_list)
        except Exception as e:
            print(f"Error classifying story {story_id} with default categories: {e}")
            category_default = "Unknown"

        try:
            category_dynamic = classify_story(embeddings, photo_list, categories=DYNAMIC_CATEGORIES)
        except Exception as e:
            print(f"Error classifying story {story_id} with dynamic categories: {e}")
            category_dynamic = "Unknown"

        try:
            caption = generate_caption(category_default, photo_list)
        except Exception as e:
            print(f"Error generating caption for story {story_id}: {e}")
            caption = "No caption available."

        # Print story details
        print(f"Story ID: {story_id}")
        print(f"Photos: {photo_list}")
        print(f"Category (Default): {category_default}")
        print(f"Category (Dynamic): {category_dynamic}")
        print(f"Caption: {caption}")
        print("-" * 40)

        # Add to results
        results[story_id] = {
            "photos": photo_list,
            "category_default": category_default,
            "category_dynamic": category_dynamic,
            "caption": caption
        }

    # Save results to JSON file in models folder
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pipeline_output.json')
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=4, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving pipeline output to JSON: {e}")

if __name__ == "__main__":
    main()
