import os
import openai

openai.api_key = os.getenv("OPENAI_API_KEY")

DEFAULT_TONES = {
    "travel": "adventurous and inspiring",
    "food": "delicious and mouth-watering",
    "fashion": "stylish and trendy",
    "nature": "peaceful and awe-inspiring",
    "technology": "innovative and forward-thinking",
    "family": "warm and heartfelt",
    "fitness": "motivational and energetic",
    "art": "creative and expressive",
}

def generate_caption(story_category, story_photos=None, tone=None):
    if tone is None:
        tone = DEFAULT_TONES.get(story_category.lower(), "engaging and relatable")

    prompt = f"Write an Instagram caption with a {tone} tone about a {story_category} story."
    if story_photos:
        photos_desc = ", ".join(story_photos)
        prompt += f" The story includes these photos: {photos_desc}."
    prompt += " Make it catchy and suitable for Instagram."

    try:
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=60,
            temperature=0.7,
            n=1,
        )
        caption = response.choices[0].message.content.strip()
        return caption
    except Exception as e:
        http_status = getattr(e, "http_status", None)
        code = getattr(e, "code", None)
        if http_status == 429 or code == "insufficient_quota":
            return f"(Mock caption) Enjoy this {tone} {story_category} moment!"
        return f"Error generating caption: {e}"
