import torch
import torch.nn.functional as F
from torch_geometric_temporal.nn.recurrent import GConvLSTM, EvolveGCNH, EvolveGCNO, GConvLSTM, TGCN, A3TGCN, DCRNN
# from GAT_LSTM import GConvLSTM_GAT
# from SAGE_LSTM import GConvSAGE_LSTM
from torch_geometric_temporal.nn.attention import TemporalConv
from torch_geometric.nn import SAGEConv, GCNConv
    
'''
Multi-branch with no physical features
'''




class IceSheetModel_Multibranch_ablation1(torch.nn.Module):
    def __init__(self, args):
        super().__init__()

        self.spatial_conv = SAGEConv(7, args.DIMENSIONALITIES[0])
        self.temporal_conv = TemporalConv(in_channels=1, out_channels=args.DIMENSIONALITIES[0], kernel_size=5)
        
        self.LAYER_FEATURE_COUNT = args.LAYER_FEATURE_COUNT
        self.ADAPTIVE = args.ADAPTIVE

        self.lin1 = torch.nn.Linear(args.DIMENSIONALITIES[0] * 2, args.DIMENSIONALITIES[1])
        self.lin2 = torch.nn.Linear(args.DIMENSIONALITIES[1], args.DIMENSIONALITIES[2])
        self.lin3 = torch.nn.Linear(args.DIMENSIONALITIES[2], args.LAYER_PREDICT_COUNT)


    def forward(self, graph_collection):

        h2 = None
        static = []

        for i in range(self.LAYER_FEATURE_COUNT):   
            e = graph_collection[i].x[:, 2:3].float()

            static.append(e)

        e = torch.cat( (graph_collection[0].x[:, :], graph_collection[1].x[:, 2].reshape(-1,1), graph_collection[2].x[:, 2].reshape(-1,1), graph_collection[3].x[:, 2].reshape(-1,1), graph_collection[4].x[:, 2].reshape(-1,1)), dim=1 )
        
        h2 = self.spatial_conv(e.float(), graph_collection[0].edge_index)
        static = torch.stack(static, dim=0)
        static = static.unsqueeze(0)
        h3 = self.temporal_conv(static).squeeze()
        h = torch.cat((h2, h3), dim=1)
        h = F.hardswish(h)
        h = self.lin1(h)
        h = F.hardswish(h)
        h = self.lin2(h)
        h = F.hardswish(h)
        h = self.lin3(h)
        return h
    