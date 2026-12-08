import numpy as np
import math

class MinimalTransformer:
    def __init__(self, vocab_size=100, d_model=64,
                 n_layers=2, max_len=50):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.max_len = max_len

        # token embedding matrix: maps token IDs to vectors
        self.embedding = np.random.randn(vocab_size, d_model) * 0.1

        # fixed positional encodings for sequence positions
        self.pos_encoding = self.create_positional_encoding()

        # transformer layers
        self.layers = []
        for _ in range(n_layers):
            # attention weight matrices
            layer = {
                'W_Q': np.random.randn(d_model, d_model) * 0.1, # query projection
                'W_K': np.random.randn(d_model, d_model) * 0.1, # key projection
                'W_V': np.random.randn(d_model, d_model) * 0.1, # value projection
                'W_O': np.random.randn(d_model, d_model) * 0.1, # output projection

                # feed-forward network weights (expand then contract)
                'W_1': np.random.randn(d_model, d_model * 4) * 0.1,  # expand
                'b_1': np.zeros(d_model * 4),
                'W_2': np.random.randn(d_model * 4, d_model) * 0.1,  # contract
                'b_2': np.zeros(d_model)
            }
            self.layers.append(layer)

        self.W_out = np.random.randn(d_model, vocab_size) * 0.1

    def create_positional_encoding(self):
        pe = np.zeros((self.max_len, self.d_model))
        position = np.arange(0, self.max_len)[:, np.newaxis]

        div_term = np.exp(np.arange(0, self.d_model, 2) *
                          -(math.log(10000.0) / self.d_model))

        pe[:, 0::2] = np.sin(position * div_term)
        # handle odd d_model: cosine columns may be one fewer than sine columns; in practice we expect always even values
        n_cos_dims = self.d_model // 2
        pe[:, 1::2] = np.cos(position * div_term[:n_cos_dims])

        return pe

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        Computes attention scores and weighted values.
        Q: [seq_len, d_k]
        K: [seq_len, d_k]
        V: [seq_len, d_v]
        Returns: output [seq_len, d_v], attention weights [seq_len, seq_len]
        """
        d_k = K.shape[-1]

        # computing attention scores, i.e., how much each position attends to others'
        scores = np.dot(Q, K.T) / math.sqrt(d_k)

        # applying causal mask (prevent looking at future tokens)
        if mask is not None:
            scores = scores + mask

        attention_weights = self.softmax(scores)

        # applying attention to values
        output = np.dot(attention_weights, V)

        return output, attention_weights

    def softmax(self, x):
        """Compute softmax values for each row of x."""
        # subtract max for numerical stability
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / np.sum(e_x, axis=-1, keepdims=True)

    def create_causal_mask(self, seq_len):
        """Create mask to prevent attending to future positions."""
        mask = np.triu(np.ones((seq_len, seq_len)) * -1e9, k=1)
        return mask

    def transformer_layer(self, x, layer_weights, mask=None):
        """
        Process input through one transformer layer.
        x: [seq_len, d_model]
        """
        # self-attention block
        Q = np.dot(x, layer_weights['W_Q'])
        K = np.dot(x, layer_weights['W_K'])
        V = np.dot(x, layer_weights['W_V'])

        attn_output, _ = self.scaled_dot_product_attention(Q, K, V, mask)
        attn_output = np.dot(attn_output, layer_weights['W_O'])

        # residual connection around attention
        x = x + attn_output

        # feed-forward network
        ffn_output = np.dot(x, layer_weights['W_1']) + layer_weights[ 'b_1']
        ffn_output = self.relu(ffn_output)
        ffn_output = np.dot(ffn_output, layer_weights['W_2']) + layer_weights['b_2']

        # residual connection around FFN
        x = x + ffn_output

        return x

    def relu(self, x):
        """ReLU activation function."""
        return np.maximum(0, x)

    def forward(self, input_ids):
        """
        Forward pass through the transformer.
        input_ids: [seq_len] array of token indices
        Returns: [seq_len, vocab_size] logits for next token prediction
        """
        seq_len = len(input_ids)
        if seq_len > self.max_len:
            raise ValueError("Sequence length exceeds model.max_len")

        # token embeddings + positional encoding
        x = self.embedding[input_ids]  # [seq_len, d_model]
        x = x + self.pos_encoding[:seq_len]

        # creating a causal mask for autoregressive generation
        mask = self.create_causal_mask(seq_len)

        # processing through transformer layers
        for layer_weights in self.layers:
            x = self.transformer_layer(x, layer_weights, mask)

        # projecting to vocabulary size
        logits = np.dot(x, self.W_out)  # [seq_len, vocab_size]

        return logits

    def generate(self, prompt, max_new_tokens=10, temperature=1.0):
        """
        Generate text autoregressively.
        prompt: list of token indices
        """
        generated = prompt.copy()

        for _ in range(max_new_tokens):
            # predictions for all positions
            logits = self.forward(generated)

            # last position's predictions
            next_token_logits = logits[-1] / temperature

            probs = self.softmax(next_token_logits)

            # sample from the distribution
            next_token = np.random.choice(self.vocab_size, p=probs)
            generated.append(next_token)

            # stopping if we hit max length
            if len(generated) >= self.max_len:
                break

        return generated

    def demonstrate_attention(self):
        """Show how attention works on a tiny example."""
        d_model = 4
        seq_len = 3

        # simplified embeddings (imagine these are word vectors)
        x = np.array([
            [1.0, 0.0, 0.0, 1.0],  # token 1: "The"
            [0.0, 1.0, 0.0, 1.0],  # token 2: "cat"
            [0.0, 0.0, 1.0, 1.0],  # token 3: "sat"
        ])

        # simple weight matrices (normally learned)
        W_Q = np.eye(d_model) * 0.5
        W_K = np.eye(d_model) * 0.5
        W_V = np.eye(d_model)

        # compute Q, K, V
        Q = np.dot(x, W_Q)
        K = np.dot(x, W_K)
        V = np.dot(x, W_V)

        # computing attention scores
        scores = np.dot(Q, K.T) / math.sqrt(d_model)

        # applying causal mask
        mask = np.triu(np.ones((seq_len, seq_len)) * -1e9, k=1)
        masked_scores = scores + mask

        # converting to probabilities
        attention_weights = self.softmax(masked_scores)

        # applying attention to values
        output = np.dot(attention_weights, V)

        print("Input embeddings X:")
        print(x)
        print("\nAttention scores (before masking):")
        print(scores)
        print("\nAttention weights (after masking and softmax):")
        print(attention_weights)
        print("\nOutput (weighted sum of values):")
        print(output)

        return attention_weights, output

def test_mini_transformer():
    """Test the transformer with a simple sequence."""
    # tiny transformer
    model = MinimalTransformer(
        vocab_size=10,  # Just 10 tokens
        d_model=16,  # Small embedding size
        n_layers=2,  # Two transformer layers
        max_len=20  # Maximum sequence length
    )

    # simulate some input tokens
    input_tokens = [1, 2, 3]  # "The cat sat"

    # forward pass
    logits = model.forward(input_tokens)
    print(f"Output shape: {logits.shape}")
    # Output: (seq_len=3, vocab_size=10)

    # generate some tokens
    generated = model.generate(input_tokens, max_new_tokens=5)
    print(f"Generated sequence: {generated}")

test_mini_transformer()
MinimalTransformer().demonstrate_attention()
