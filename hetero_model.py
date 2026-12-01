"""
Heterogeneous Graph Neural Network (HeteroMovieGNN) using PyTorch Geometric.

Combines relation-specific message passing via HeteroConv:
- SAGEConv on collaborative interaction edges ('user' <-> 'movie')
- Multi-head GATConv on semantic ontology & preference edges ('movie' <-> 'genre', 'user' <-> 'genre')
Includes residual connections, LayerNorm per node type, and an MLP link predictor.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv, GATConv, Linear


class HeteroMovieGNN(nn.Module):
    """Multi-relational Heterogeneous GNN for Link Prediction on User-Movie-Genre graphs."""

    def __init__(self, node_feature_dims, num_nodes_dict, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.node_types = list(node_feature_dims.keys())

        # Node-type-specific feature projection + learnable node embedding
        self.feat_proj = nn.ModuleDict()
        self.node_emb = nn.ModuleDict()
        for ntype in self.node_types:
            self.feat_proj[ntype] = Linear(node_feature_dims[ntype], hidden_dim)
            self.node_emb[ntype] = nn.Embedding(num_nodes_dict[ntype], hidden_dim)
            nn.init.xavier_uniform_(self.node_emb[ntype].weight)

        # Layer 1: Heterogeneous Convolution across 6 directed edge types
        self.conv1 = HeteroConv(
            {
                ('user', 'rates', 'movie'): SAGEConv((-1, -1), hidden_dim, aggr='mean'),
                ('movie', 'rev_rates', 'user'): SAGEConv((-1, -1), hidden_dim, aggr='mean'),
                ('movie', 'belongs_to', 'genre'): GATConv((-1, -1), hidden_dim, heads=2, concat=False, add_self_loops=False, dropout=dropout),
                ('genre', 'has_movie', 'movie'): GATConv((-1, -1), hidden_dim, heads=2, concat=False, add_self_loops=False, dropout=dropout),
                ('user', 'prefers', 'genre'): GATConv((-1, -1), hidden_dim, heads=2, concat=False, add_self_loops=False, dropout=dropout),
                ('genre', 'preferred_by', 'user'): GATConv((-1, -1), hidden_dim, heads=2, concat=False, add_self_loops=False, dropout=dropout),
            },
            aggr='sum',
        )

        # Layer 2: Second-hop Heterogeneous Convolution
        self.conv2 = HeteroConv(
            {
                ('user', 'rates', 'movie'): SAGEConv((-1, -1), hidden_dim, aggr='mean'),
                ('movie', 'rev_rates', 'user'): SAGEConv((-1, -1), hidden_dim, aggr='mean'),
                ('movie', 'belongs_to', 'genre'): GATConv((-1, -1), hidden_dim, heads=2, concat=False, add_self_loops=False, dropout=dropout),
                ('genre', 'has_movie', 'movie'): GATConv((-1, -1), hidden_dim, heads=2, concat=False, add_self_loops=False, dropout=dropout),
                ('user', 'prefers', 'genre'): GATConv((-1, -1), hidden_dim, heads=2, concat=False, add_self_loops=False, dropout=dropout),
                ('genre', 'preferred_by', 'user'): GATConv((-1, -1), hidden_dim, heads=2, concat=False, add_self_loops=False, dropout=dropout),
            },
            aggr='sum',
        )

        self.norms1 = nn.ModuleDict({ntype: nn.LayerNorm(hidden_dim) for ntype in self.node_types})
        self.norms2 = nn.ModuleDict({ntype: nn.LayerNorm(hidden_dim) for ntype in self.node_types})
        self.dropout = nn.Dropout(dropout)

        # Link Prediction Classifier Head: takes [h_u, h_m, h_u * h_m]
        self.link_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 32),
            nn.ELU(),
            nn.Linear(32, 1),
        )

    def encode(self, x_dict, edge_index_dict):
        # Initial projected embeddings per node type
        h0 = {}
        for ntype in self.node_types:
            feat_h = self.feat_proj[ntype](x_dict[ntype])
            id_h = self.node_emb[ntype].weight
            h0[ntype] = F.elu(feat_h + id_h)

        # Message passing layer 1 with residual & LayerNorm
        out1 = self.conv1(h0, edge_index_dict)
        h1 = {}
        for ntype in self.node_types:
            msg = out1[ntype] if ntype in out1 else 0.0
            h1[ntype] = self.norms1[ntype](h0[ntype] + self.dropout(F.elu(msg)))

        # Message passing layer 2 with residual & LayerNorm
        out2 = self.conv2(h1, edge_index_dict)
        h2 = {}
        for ntype in self.node_types:
            msg = out2[ntype] if ntype in out2 else 0.0
            h2[ntype] = self.norms2[ntype](h1[ntype] + F.elu(msg))

        return h2

    def predict_logits(self, h_u, h_m):
        interaction = torch.cat([h_u, h_m, h_u * h_m], dim=-1)
        return self.link_predictor(interaction).squeeze(-1)

    def predict_probs(self, h_u, h_m):
        return torch.sigmoid(self.predict_logits(h_u, h_m))

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        z_dict = self.encode(x_dict, edge_index_dict)
        u_idx, m_idx = edge_label_index[0], edge_label_index[1]
        return self.predict_logits(z_dict['user'][u_idx], z_dict['movie'][m_idx])
