import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        # Step 1: [M,512] -> [512,M]
        transposed = texts.T

        # Step 2: [N,512] @ [512,M] -> [N,M]
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
        # Step 1: paired-batch cosine similarities; [B,B]
        scores = self.similarity(images, texts)

        # Step 2
        scale = np.exp(self.weights['logit_scale'])

        # Step 3: logits; [B,B]
        logits = scores * scale

        # Step 4
        losses = []
        for direction in (logits, logits.T):
            # Step 5
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # Step 6: exp then sum over candidates; [B]
            exponentials = np.exp(shifted)
            sums = exponentials.sum(axis=1)

            # Step 7: -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i]
            row_losses = [
                math.log(float(sums[i])) - float(shifted[i, i])
                for i in range(shifted.shape[0])
            ]

            # Step 8: average row losses for this direction
            losses.append(float(sum(row_losses) / len(row_losses)))

        # Step 9: average both directions, return Python scalar
        return float(sum(losses) / len(losses))

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        order = list(range(len(scores)))
        order.sort(key=lambda index: -float(scores[index]))
        return np.array(order, dtype='int64')