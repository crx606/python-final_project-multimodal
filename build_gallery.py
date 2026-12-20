"""Build the local multimodal gallery from demo_data/cases.json."""
import json
from pathlib import Path
import numpy as np
from clip import CLIP

BASE_DIR = Path(__file__).resolve().parent
DEMO_DIR = BASE_DIR / 'demo_data'
GALLERY_DIR = BASE_DIR / 'gallery'


def build(model=None):
    if model is None:
        model = CLIP()

    with (DEMO_DIR / 'cases.json').open(encoding='utf-8') as f:
        demo = json.load(f)

    gallery = demo['gallery']
    records = []
    img_features = []
    text_features = []

    for row in gallery:
        img_path = DEMO_DIR / row['image']
        text = row['text']

        img_feat = model.encode_image(img_path)[0]
        text_feat = model.encode_text(text)[0]

        img_features.append(img_feat)
        text_features.append(text_feat)

        records.append({
            'article_id': row['article_id'],
            'image': row['image'],
            'caption': row['caption'],
            'headline': row['headline'],
            'text': text,
            'url': row.get('url', '')
        })

    GALLERY_DIR.mkdir(exist_ok=True)

    with (GALLERY_DIR / 'records.json').open('w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    np.save(GALLERY_DIR / 'img_features.npy',
            np.stack(img_features).astype(np.float32))
    np.save(GALLERY_DIR / 'text_features.npy',
            np.stack(text_features).astype(np.float32))

    print(f'Gallery built: {len(records)} records -> {GALLERY_DIR}')


if __name__ == '__main__':
    build()