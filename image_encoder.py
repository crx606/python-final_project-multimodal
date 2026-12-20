import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        mean = x.mean(axis=-1, keepdims=True)
        centered = x - mean
        variance = (centered * centered).mean(axis=-1, keepdims=True)
        normalized = centered / np.sqrt(variance + 1e-5)
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight'] # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 64

    def split_heads(self, x):
        """TODO-02: Split D features into H heads; D=768,H=12 or D=512,H=8."""
        # Step 1: [B,L,D] -> [B,L,H,64]
        x = x.reshape(x.shape[0], x.shape[1], self.heads, self.head_dim)

        # Step 2: [B,L,H,64] -> [B,H,L,64]
        x = x.transpose(0, 2, 1, 3)
        return x

    def __call__(self, x, causal=False):
        """TODO-03: Compute H-head attention; input/output [B,L,D]."""
        batch, length, width = x.shape

        # Step 1: [B,L,D] -> [B,L,3D]
        qkv = x @ self.qkv_weight.T + self.qkv_bias

        # Step 2: Slice into Q, K, V, each [B,L,D]
        q = qkv[..., :width]
        k = qkv[..., width:2 * width]
        v = qkv[..., 2 * width:]

        # Step 3: Split each into heads; [B,L,D] -> [B,H,L,64]
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # Step 4: Transpose K's last two axes; [B,H,L,64] -> [B,H,64,L]
        k_t = k.transpose(0, 1, 3, 2)

        # Step 5: Q @ K^T / sqrt(64); [B,H,L,L]
        scores = (q @ k_t) / math.sqrt(self.head_dim)

        # Step 7: Causal mask: query i only sees keys 0..i
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # Step 8: Subtract row max for stability; [B,H,L,1]
        shifted = scores - scores.max(axis=-1, keepdims=True)

        # Step 9: Exponentiate; [B,H,L,L]
        weights = np.exp(shifted)

        # Step 10: Normalize each row; [B,H,L,L]
        weights = weights / weights.sum(axis=-1, keepdims=True)

        # Step 11: Weighted sum of values; [B,H,L,64]
        out = weights @ v

        # Step 12: Move tokens before heads; [B,H,L,64] -> [B,L,H,64]
        out = out.transpose(0, 2, 1, 3)

        # Step 13: Join heads back; [B,L,H,64] -> [B,L,D]
        out = out.reshape(batch, length, self.width)

        # Step 14: Output projection; [B,L,D]
        return out @ self.out_weight.T + self.out_bias


class GELU:
    def __call__(self, x):
        values = x.reshape(-1)
        activated = []
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix + '.ln_1.weight'],
                               weights[prefix + '.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix + '.ln_2.weight'],
                               weights[prefix + '.ln_2.bias'])
        self.attention = MultiHeadAttention(weights, prefix + '.attn', heads)
        self.fc1_weight = weights[prefix + '.mlp.c_fc.weight']    # [4D,D]
        self.fc1_bias = weights[prefix + '.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix + '.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix + '.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04: Connect attention, MLP and residual paths; [B,L,D]."""
        # Step 1
        normed = self.norm1(x)

        # Step 2
        attn = self.attention(normed, causal=causal)

        # Step 3: first residual
        x = x + attn

        # Step 4
        normed = self.norm2(x)

        # Step 5: [B,L,D] -> [B,L,4D]
        hidden = normed @ self.fc1_weight.T + self.fc1_bias

        # Step 6
        hidden = self.gelu(hidden)

        # Step 7: [B,L,4D] -> [B,L,D]
        mlp = hidden @ self.fc2_weight.T + self.fc2_bias

        # Step 8: second residual
        return x + mlp


class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)  # [768,3072]
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'],
                                  weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'],
                                   weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # [768,512]

    def patchify(self, images):
        """TODO-01: Split [B,3,224,224] into forty-nine 32x32 patches; [B,49,3072]."""
        batch = images.shape[0]

        # Step 1: [B,3,224,224] -> [B,3,7,32,7,32]
        patches = images.reshape(batch, 3, 7, 32, 7, 32)

        # Step 2: [B,3,7,32,7,32] -> [B,7,7,3,32,32]
        patches = patches.transpose(0, 2, 4, 1, 3, 5)

        # Step 3: [B,7,7,3,32,32] -> [B,49,3072]
        patches = patches.reshape(batch, 49, 3 * 32 * 32)
        return patches

    def embed(self, images):
        """TODO-05: Build visual tokens and add learned positions; [B,50,768]."""
        # Step 1
        patches = self.patchify(images)

        # Step 2: [B,49,3072] @ [3072,768] -> [B,49,768]
        x = patches @ self.patch_weight.T

        # Step 3
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # Step 4: Prepend CLS; [B,50,768]
        x = np.concatenate([cls, x], axis=1)

        # Step 5: Add positional embedding; [B,50,768]
        x = x + self.position
        return x

    def __call__(self, images):
        """TODO-06: Return unit-length image vectors; [B,512]."""
        # Step 1
        x = self.embed(images)

        # Step 2
        x = self.pre_norm(x)

        # Step 3: 12 Transformer layers, image tokens all visible
        for block in self.blocks:
            x = block(x, causal=False)

        # Step 4: Select CLS token zero; [B,50,768] -> [B,768]
        x = x[:, 0, :]

        # Step 5: Normalize CLS then project; [B,512]
        x = self.post_norm(x)
        output = x @ self.projection

        # Step 6: Row lengths; [B,1]
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 7: Clamp small lengths
        lengths[lengths < 1e-12] = 1e-12

        # Step 8: Unit-normalize; [B,512]
        return output / lengths