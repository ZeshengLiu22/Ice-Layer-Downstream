import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, GCNConv, SAGEConv
from torch_geometric_temporal.nn.attention import TemporalConv

from attention import EncoderLayer
# from positional_encoding import AddLaplacianEigenvectorPE
    
class STGRIT(torch.nn.Module):
    def __init__(self, args):
        super().__init__()

        self.num_layers = 2# args.NUM_LAYERS

        # spatial part
        self.gcn1 = SAGEConv(in_channels=3, out_channels=args.DIMENSIONALITIES[0])
        self.gcn2 = SAGEConv(in_channels=3, out_channels=args.DIMENSIONALITIES[0])
        self.gcn3 = SAGEConv(in_channels=3, out_channels=args.DIMENSIONALITIES[0])
        self.gcn4 = SAGEConv(in_channels=3, out_channels=args.DIMENSIONALITIES[0])
        self.gcn5 = SAGEConv(in_channels=3, out_channels=args.DIMENSIONALITIES[0])

        # Spatial part
        self.attn_layers_s = nn.ModuleList(
            [
                EncoderLayer(embed_dim=args.DIMENSIONALITIES[0], num_heads=8, ff_hidden_dim=512, dropout=0.05)
                for _ in range(self.num_layers)
            ]
        )

        self.attn_layers_t = nn.ModuleList(
            [
                EncoderLayer(embed_dim=args.DIMENSIONALITIES[0], num_heads=8, ff_hidden_dim=512, dropout=0.05)
                for _ in range(self.num_layers)
            ]
        )
        
        # final prediction
        self.temporal_proj = nn.Linear(5, 15)

        self.lin1 = torch.nn.Linear(args.DIMENSIONALITIES[0], args.DIMENSIONALITIES[1])
        self.lin2 = torch.nn.Linear(args.DIMENSIONALITIES[1], args.DIMENSIONALITIES[2])
        self.lin3 = torch.nn.Linear(args.DIMENSIONALITIES[2], 1)


    def forward(self, graph_collection):

        static = [
            self.gcn1(graph_collection[0].x.float(), graph_collection[0].edge_index),
            self.gcn2(graph_collection[1].x.float(), graph_collection[0].edge_index),
            self.gcn3(graph_collection[2].x.float(), graph_collection[0].edge_index),
            self.gcn4(graph_collection[3].x.float(), graph_collection[0].edge_index),
            self.gcn5(graph_collection[4].x.float(), graph_collection[0].edge_index),
        ]

        static = torch.stack(static, dim=0)
        out = static.unsqueeze(0) # (1, 5, 256, 256)
        
        for i in range(self.num_layers):
            residual = out.clone()
            out = self.attn_layers_t[i](out, dim=1)
            out = out + residual
            residual = out.clone()
            out = self.attn_layers_s[i](out, dim=2)
            out = out + residual

        out = out.transpose(1, 3) # (1, 256, 256, 5)
        out = self.temporal_proj(out).transpose(1, 3).squeeze(0) # (1, 15, 256, 256)

        out = F.hardswish(out)
        out = self.lin1(out)
        out = F.hardswish(out)
        out = self.lin2(out)
        out = F.hardswish(out)
        out = self.lin3(out).squeeze(-1).transpose(0, 1)
        
        return out



class GRIT(torch.nn.Module):
    def __init__(self, args):
        super().__init__()

        # spatial part
        self.gcn1 = SAGEConv(in_channels=3, out_channels=args.DIMENSIONALITIES[0])
        self.gcn2 = SAGEConv(in_channels=3, out_channels=args.DIMENSIONALITIES[0])
        self.gcn3 = SAGEConv(in_channels=3, out_channels=args.DIMENSIONALITIES[0])
        self.gcn4 = SAGEConv(in_channels=3, out_channels=args.DIMENSIONALITIES[0])
        self.gcn5 = SAGEConv(in_channels=3, out_channels=args.DIMENSIONALITIES[0])

        # temporal part
        self.tmporal_attention = EncoderLayer(embed_dim=args.DIMENSIONALITIES[0], num_heads=8, ff_hidden_dim=512)
        
        # final prediction
        self.conv1 = nn.Conv2d(in_channels=5, out_channels=15, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=15, out_channels=15, kernel_size=(1, 256))
        


    def forward(self, graph_collection):

        static = [
            self.gcn1(graph_collection[0].x.float(), graph_collection[0].edge_index),
            self.gcn2(graph_collection[1].x.float(), graph_collection[0].edge_index),
            self.gcn3(graph_collection[2].x.float(), graph_collection[0].edge_index),
            self.gcn4(graph_collection[3].x.float(), graph_collection[0].edge_index),
            self.gcn5(graph_collection[4].x.float(), graph_collection[0].edge_index),
        ]

        static = torch.stack(static, dim=0)
        static = static.unsqueeze(0) # (1, 5, 256, 256)

        out = self.tmporal_attention(static, dim=1) # (1, 5, 256, 256)

        out = self.conv1(out) # (1, 15, 256, 256)
        out = self.conv2(out) # (1, 15, 256, 1)

        out = out.squeeze(0) # (15, 256, 1)
        out = out.squeeze(-1) # (15, 256)
        out = out.transpose(0, 1) # (256, 15)
        return out
