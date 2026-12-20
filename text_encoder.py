import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # [49408,512]
        self.position = weights['positional_embedding']    # [77,512]
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'],
                                   weights['ln_final.bias'])
        self.projection = weights['text_projection']       # [512,512]

    def embed(self, tokens):
        """Provided: Look up word vectors and add the learned positions."""
        words = self.embedding[tokens]
        return words + self.position

    def __call__(self, tokens):
        """TODO-07: Pool the EOT text token and return unit vectors; [B,512]."""
        # Step 1
        x = self.embed(tokens)

        # Step 2: 12 causal Transformer layers
        for block in self.blocks:
            x = block(x, causal=True)

        # Step 3
        x = self.post_norm(x)

        # Step 4: Locate the first EOT=49407 token for each sample; [B]
        eot_positions = []
        for row in range(tokens.shape[0]):
            position = tokens.shape[1] - 1
            for col in range(tokens.shape[1]):
                if int(tokens[row, col]) == 49407:
                    position = col
                    break
            eot_positions.append(position)

        # Step 5: Slice one EOT vector per sample, then stack; [B,512]
        output = np.stack(
            [x[row, eot_positions[row], :] for row in range(tokens.shape[0])],
            axis=0
        )

        # Step 6: Project into shared space; [B,512]
        output = output @ self.projection

        # Step 7
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 8
        lengths[lengths < 1e-12] = 1e-12

        # Step 9
        return output / lengths