import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualNorm(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, residual):
        return self.norm(x + residual)
    
class Feedforward(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))

class MultiHeadAttention(nn.Module):
    '''
    Perform Attention on the -2 dimension of the input tensor.
    Input shape: (batch_size, ..., len, embed_dim)
    Output shape: (batch_size, ..., len, embed_dim)
    '''
    def __init__(self, embed_dim, num_heads):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads

        self.head_dim = embed_dim // num_heads

        self.query_fc = nn.Linear(embed_dim, embed_dim)
        self.key_fc = nn.Linear(embed_dim, embed_dim)
        self.value_fc = nn.Linear(embed_dim, embed_dim)

        self.fc_out = nn.Linear(embed_dim, embed_dim)
        

    def forward(self, query, key, value):
        '''
        Input:
            query: (batch_size, ..., len, embed_dim)
            key: (batch_size, ..., len, embed_dim)
            value: (batch_size, ..., len, embed_dim)
        '''
        batch_size = query.size(0)
        len = query.size(-2)

        # dim: (batch_size, ..., len, embed_dim)
        query = self.query_fc(query)
        key = self.key_fc(key)
        value = self.value_fc(value)

        # dim: (batch_size * num_heads, ..., len, head_dim)
        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0)

        # dim: (batch_size * num_heads, ..., head_dim, len)
        key = key.transpose(-2, -1)  

        # dim: (batch_size * num_heads, ..., len, len)
        attention = torch.matmul(query, key) / math.sqrt(self.head_dim)
        attention = F.softmax(attention, dim=-1)

        # dim: (batch_size * num_heads, ..., len, head_dim)
        out = torch.matmul(attention, value) 
        out = torch.cat(torch.split(out, batch_size, dim=0), dim=-1)

        # dim: (batch_size, ..., len, embed_dim)
        out = self.fc_out(out)
        return out
    

class EncoderLayer(nn.Module):
    '''
    A general encoder layer for both spatial and temporal cases.
    '''
    def __init__(self, embed_dim, num_heads, ff_hidden_dim, dropout=0.05):
        super().__init__()
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.ff = Feedforward(embed_dim, ff_hidden_dim)
        self.norm1 = ResidualNorm(embed_dim)
        self.norm2 = ResidualNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, dim=-2):
        '''
        Input x: (batch_size, ..., len, embed_dim)
        '''
        # Tune whether the attention is performed on the temporal or spatiual dimension
        x = x.transpose(dim, -2)
        residual = x
        out = self.attn(x, x, x)
        out = self.dropout1(out)
        out = self.norm1(out, residual)

        residual = out
        out = self.ff(out)
        out = self.dropout2(out)
        out = self.norm2(out, residual)
        out = out.transpose(dim, -2)
        return out
    

if __name__ == "__main__":
    # Test the EncoderLayer
    embed_dim = 256
    num_heads = 8
    hidden_dim = 512
    layer = EncoderLayer(embed_dim, num_heads, hidden_dim)
    x = torch.rand(1, 5, 256, 256)
    out = layer(x)
    print(out.size())