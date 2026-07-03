import torch

from embeddings import TokenEmbedding
from positional_encoding import PositionalEncoding
from encoder_block import EncoderBlock

batch_size = 2
sequence_length = 10
vocab_size = 1000
d_model = 512
num_heads = 8
hidden_dim = 2048

x = torch.randint(0, vocab_size, (batch_size, sequence_length))

print("Input token IDs:", x.shape)

embedding = TokenEmbedding(vocab_size, d_model)
positional_encoding = PositionalEncoding(d_model)
encoder_block = EncoderBlock(d_model, num_heads, hidden_dim)

x = embedding(x)
print("After embedding:", x.shape)

x = positional_encoding(x)
print("After positional encoding:", x.shape)

x = encoder_block(x)
print("After encoder block:", x.shape)
