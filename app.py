"""FastAPI multimodal retrieval web app for Project 5."""
import base64
import html
import io
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from clip import CLIP
import build_gallery

BASE_DIR = Path(__file__).resolve().parent
DEMO_DIR = BASE_DIR / 'demo_data'
GALLERY_DIR = BASE_DIR / 'gallery'

app = FastAPI(title='Multimodal Retrieval Search')
app.mount('/demo_data', StaticFiles(directory=str(DEMO_DIR)), name='demo_data')

model = None
records = None
img_features = None
text_features = None


def ensure_gallery():
    global model, records, img_features, text_features

    if model is None:
        model = CLIP()

    need_build = (
        not (GALLERY_DIR / 'records.json').exists()
        or not (GALLERY_DIR / 'img_features.npy').exists()
        or not (GALLERY_DIR / 'text_features.npy').exists()
    )
    if need_build:
        build_gallery.build(model)

    with (GALLERY_DIR / 'records.json').open(encoding='utf-8') as f:
        records = json.load(f)

    img_features = np.load(GALLERY_DIR / 'img_features.npy')
    text_features = np.load(GALLERY_DIR / 'text_features.npy')


def rank_scores(scores):
    order = list(range(len(scores)))
    order.sort(key=lambda i: -float(scores[i]))
    return order


def score_chart(scores, highlight_index, title='Match Scores'):
    fig, ax = plt.subplots(figsize=(8, 3))
    x = list(range(1, len(scores) + 1))
    colors = ['#b0c4de'] * len(scores)
    colors[highlight_index] = '#1f77b4'

    ax.bar(x, scores, color=colors)
    ax.set_xlabel('Gallery Row')
    ax.set_ylabel('Score')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{i:02d}' for i in x], fontsize=8)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.margins(y=0.15)

    top_score = float(scores[highlight_index])
    ax.text(highlight_index + 1, top_score,
            f'{top_score:.3f}', ha='center', va='bottom', fontsize=9)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def render_page(title, content):
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(title)}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f5f7fa; color: #222; }}
.container {{ max-width: 1000px; margin: 0 auto; padding: 24px; }}
h1 {{ font-size: 28px; }}
.card {{ background: white; border-radius: 10px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }}
form {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
input[type=text] {{ flex: 1; min-width: 240px; padding: 10px 12px; border: 1px solid #ccc; border-radius: 6px; font-size: 15px; }}
input[type=file] {{ flex: 1; }}
button {{ padding: 10px 18px; border: none; border-radius: 6px; background: #1f77b4; color: white; font-size: 15px; cursor: pointer; }}
button:hover {{ background: #155a8a; }}
.result-item {{ display: flex; gap: 14px; align-items: flex-start; padding: 12px 0; border-bottom: 1px solid #eee; }}
.result-item img {{ width: 120px; height: auto; border-radius: 6px; object-fit: cover; }}
.result-rank {{ font-weight: 700; font-size: 18px; color: #1f77b4; min-width: 40px; }}
.result-text {{ flex: 1; }}
.result-score {{ color: #555; font-size: 14px; }}
.chart {{ margin-top: 16px; }}
.chart img {{ max-width: 100%; border-radius: 6px; }}
.nav a {{ color: #1f77b4; text-decoration: none; }}
.error {{ color: #b00020; }}
</style>
</head>
<body>
<div class="container">
<h1>Multimodal Retrieval Search</h1>
<div class="nav"><a href="/">Home</a></div>
{content}
</div>
</body>
</html>'''


def home_content():
    return '''
<div class="card">
  <h2>Text → Image Search</h2>
  <form action="/search_text" method="post">
    <input type="text" name="query" placeholder="e.g. a panda" required>
    <button type="submit">Search Photos</button>
  </form>
</div>
<div class="card">
  <h2>Image → Caption Search</h2>
  <form action="/search_image" method="post" enctype="multipart/form-data">
    <input type="file" name="file" accept="image/*" required>
    <button type="submit">Search Captions</button>
  </form>
</div>
'''


@app.get('/', response_class=HTMLResponse)
def home():
    return HTMLResponse(render_page('Multimodal Retrieval', home_content()))


@app.post('/search_text', response_class=HTMLResponse)
def search_text(query: str = Form(...)):
    ensure_gallery()
    safe_query = html.escape(query)

    query_feature = model.encode_text(query)[0]
    scores = img_features @ query_feature
    order = rank_scores(scores)

    top_k = 5
    top_indices = order[:top_k]
    chart = score_chart(scores, int(order[0]), title=f'Text Query: {query}')

    items = []
    for rank, idx in enumerate(top_indices, 1):
        row = records[idx]
        items.append(f'''
        <div class="result-item">
          <div class="result-rank">{rank}</div>
          <img src="/demo_data/{row['image']}" alt="{html.escape(row['headline'])}">
          <div class="result-text">
            <div><strong>{html.escape(row['headline'])}</strong></div>
            <div>{html.escape(row['caption'])}</div>
            <div class="result-score">Row {idx + 1:02d} · score {float(scores[idx]):.3f} · {html.escape(row['article_id'])}</div>
          </div>
        </div>''')

    content = f'''
    <div class="card">
      <h2>Text → Image: "{safe_query}"</h2>
      <p>Top {top_k} matches</p>
      {''.join(items)}
      <div class="chart"><img src="data:image/png;base64,{chart}" alt="score chart"></div>
      <p><a href="/">← Back</a></p>
    </div>'''
    return HTMLResponse(render_page('Text Search Results', content))


@app.post('/search_image', response_class=HTMLResponse)
async def search_image(file: UploadFile = File(...)):
    ensure_gallery()
    filename = file.filename or 'upload.jpg'
    safe_filename = html.escape(filename)
    suffix = Path(filename).suffix or '.jpg'

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        query_feature = model.encode_image(tmp_path)[0]
    except Exception as e:
        return HTMLResponse(render_page(
            'Error',
            f'<div class="card error">Failed to process image: {html.escape(str(e))}</div>'
        ))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    scores = text_features @ query_feature
    order = rank_scores(scores)

    top_k = 5
    top_indices = order[:top_k]
    chart = score_chart(scores, int(order[0]), title='Image Query Match Scores')

    items = []
    for rank, idx in enumerate(top_indices, 1):
        row = records[idx]
        items.append(f'''
        <div class="result-item">
          <div class="result-rank">{rank}</div>
          <div class="result-text">
            <div><strong>{html.escape(row['headline'])}</strong></div>
            <div>{html.escape(row['caption'])}</div>
            <div class="result-score">Row {idx + 1:02d} · score {float(scores[idx]):.3f} · {html.escape(row['article_id'])}</div>
          </div>
        </div>''')

    content = f'''
    <div class="card">
      <h2>Image → Caption Search</h2>
      <p>Uploaded: {safe_filename}</p>
      {''.join(items)}
      <div class="chart"><img src="data:image/png;base64,{chart}" alt="score chart"></div>
      <p><a href="/">← Back</a></p>
    </div>'''
    return HTMLResponse(render_page('Image Search Results', content))