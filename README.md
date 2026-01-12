# AI Photo Story Curator

Automatically generates Instagram-ready photo stories with captions, hashtags, and category labels.

## Features
- Generate CLIP embeddings for your photos
- Group photos into stories
- Classify stories using default & dynamic categories
- Generate captions (OpenAI GPT or mock fallback)
- Prepare Instagram-ready posts with multiple caption variations and emojis

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Set your OpenAI API key: `export OPENAI_API_KEY="your_key"`
3. Place images in `backend/app/images/`
4. Run pipeline: `python -m backend.app.models.pipeline`
5. Generate IG posts: `python backend/app/models/generate_ig_posts.py`