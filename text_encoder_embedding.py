import torch
import torch.nn as nn

class myembedlayer(nn.Module):
    def __init__(self, vocab_sz,d_model):
        super().__init__()
        self.embed = nn.Embedding(vocab_sz, d_model)

    def forward(self, x):
        return self.embed(x)



test_text = "My embedding test text" #test text
vocab = {
    "<UNK>": 0,
    "<PAD>": 1,
    "my" : 2,
    "embedding" : 3,
    "test" : 4,
    "text" : 5

}

tokens = test_text.lower().split() #turns "My embedding test text" to ["My", "embedding", ""test, "text"]

ids = [vocab.get(token, vocab["<UNK>"]) for token in tokens] # converts the values in the list to their ids from the vocab

token_id = torch.tensor([ids]) #converts the list into a tensor

Embedding = myembedlayer(6,10) #Embedding is an object by doing this you have created an object of the myembedlayer called Embedding

output = Embedding (token_id)


for token, token_id, vector in zip(tokens, ids, output[0]):
    print( "Token :", token, "Token ID", token_id, "Vector", vector)