import json
import os
import random

# Load pipeline output
with open("backend/app/models/pipeline_output.json", "r") as f:
    stories = json.load(f)

# Optional: simple hashtag generator based on categories
def generate_hashtags(category):
    category_tags = {
        "Friends": ["#friends", "#fun", "#squad"],
        "Family": ["#familytime", "#love", "#home"],
        "Recap": ["#memories", "#recap", "#highlights"],
        "Track": ["#trackandfield", "#runners", "#sports"],
        "Adventure": ["#adventure", "#explore", "#travel"],
        "Travel": ["#travel", "#wanderlust", "#vacation"],
        "Nature": ["#nature", "#outdoors", "#photography"]
    }
    return " ".join(category_tags.get(category, ["#instagood", "#photo"]))  # fallback

# Emoji support for each category
category_emojis = {
    "Friends": "👯‍♂️🎉✨",
    "Family": "👨‍👩‍👧‍👦❤️🏠",
    "Recap": "📸📝🎞️",
    "Track": "🏃‍♂️🏅🔥",
    "Adventure": "🧭🌄🚀",
    "Travel": "✈️🌍🧳",
    "Nature": "🌿🌸🌞"
}

# Function to generate multiple caption variations with slight modifications and emojis
def generate_caption_variations(story):
    base_caption = story["caption"]
    category = story["category_dynamic"]
    emojis = category_emojis.get(category, "✨📷")
    hashtags = generate_hashtags(category)

    variations = []

    # Variation 1: Original caption + emojis + hashtags
    variations.append(f"{base_caption} {emojis}\n\n{hashtags}")

    # Variation 2: Add a casual phrase before caption + emojis + hashtags
    casual_phrases = ["Check this out:", "Loving these moments:", "Can't get enough of this:"]
    phrase = random.choice(casual_phrases)
    variations.append(f"{phrase} {base_caption} {emojis}\n\n{hashtags}")

    # Variation 3: Add a question or call-to-action + emojis + hashtags
    ctas = ["What do you think?", "Tag your bestie!", "Who else relates?"]
    cta = random.choice(ctas)
    variations.append(f"{base_caption} {emojis}\n\n{hashtags}\n{cta}")

    return variations

# Generate Instagram-ready posts with multiple caption variations
ig_posts = []
for story_id, story in stories.items():
    captions = generate_caption_variations(story)
    post = {
        "story_id": story_id,
        "photos": story["photos"],  # keep order
        "captions": captions,
        "category_default": story["category_default"],
        "category_dynamic": story["category_dynamic"]
    }
    ig_posts.append(post)

# Save IG-ready posts to JSON for later use
output_file = "backend/app/models/ig_posts.json"
with open(output_file, "w") as f:
    json.dump(ig_posts, f, indent=4)

print(f"Instagram-ready posts saved to {output_file}")