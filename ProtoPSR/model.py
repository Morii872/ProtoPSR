import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module


class Encoder_overall(Module):
    def __init__(
        self,
        dim_in_feat_omics1,
        dim_out_feat_omics1,
        dim_in_feat_omics2,
        dim_out_feat_omics2,
        dim_in_feat_omics3=None,
        dim_out_feat_omics3=None,
        dropout=0.0,
        act=F.relu,
    ):
        super(Encoder_overall, self).__init__()
        self.dropout = dropout
        self.act = act

        self.dim_in_feat_omics1 = dim_in_feat_omics1
        self.dim_in_feat_omics2 = dim_in_feat_omics2
        self.dim_out_feat_omics1 = dim_out_feat_omics1
        self.dim_out_feat_omics2 = dim_out_feat_omics2

        dim_in_feats = [dim_in_feat_omics1, dim_in_feat_omics2]
        dim_out_feats = [dim_out_feat_omics1, dim_out_feat_omics2]
        if dim_in_feat_omics3 is not None and dim_out_feat_omics3 is not None:
            self.dim_in_feat_omics3 = dim_in_feat_omics3
            self.dim_out_feat_omics3 = dim_out_feat_omics3
            dim_in_feats.append(dim_in_feat_omics3)
            dim_out_feats.append(dim_out_feat_omics3)

        self.n_omics = len(dim_in_feats)

        for idx, (dim_in, dim_out) in enumerate(zip(dim_in_feats, dim_out_feats), start=1):
            setattr(
                self,
                f"conv1X1_omics{idx}",
                nn.Conv2d(in_channels=2, out_channels=1, kernel_size=1, stride=1, padding=0),
            )
            setattr(self, f"encoder_omics{idx}", Encoder(dim_in, dim_out))
            setattr(self, f"decoder_omics{idx}", Decoder(dim_out, dim_in))

        self.MLP = MLP(
            self.dim_out_feat_omics1 * self.n_omics,
            self.dim_out_feat_omics1,
            self.dim_out_feat_omics1,
        )

    def forward(self, *args):
        if len(args) != self.n_omics * 3:
            raise ValueError(
                f"Expected {self.n_omics * 3} inputs for {self.n_omics} omics, got {len(args)}."
            )

        features = args[: self.n_omics]
        adj_args = args[self.n_omics :]
        adj_spatial = adj_args[0::2]
        adj_feature = adj_args[1::2]

        emb_latents = []
        for idx, (feature, spatial_adj, feature_adj) in enumerate(
            zip(features, adj_spatial, adj_feature), start=1
        ):
            cat_adj = torch.cat((spatial_adj.unsqueeze(0), feature_adj.unsqueeze(0)), dim=0)
            graph_adj = getattr(self, f"conv1X1_omics{idx}")(cat_adj).squeeze(0)
            encoder_output = getattr(self, f"encoder_omics{idx}")(feature, graph_adj)
            if isinstance(encoder_output, tuple):
                encoder_output = encoder_output[1]
            emb_latents.append(encoder_output)

        emb_latent_combined = self.MLP(torch.cat(tuple(emb_latents), dim=1))

        results = {
            f"emb_latent_omics{idx}": emb
            for idx, emb in enumerate(emb_latents, start=1)
        }
        results["emb_latent_combined"] = emb_latent_combined

        for idx, spatial_adj in enumerate(adj_spatial, start=1):
            results[f"emb_recon_omics{idx}"] = getattr(self, f"decoder_omics{idx}")(
                emb_latent_combined,
                spatial_adj,
            )

        return results


'''
---------------------
Encoder & Decoder functions
author: Yahui Long https://github.com/JinmiaoChenLab/SpatialGlue
AGPL-3.0 LICENSE
---------------------
'''


class Encoder(Module):
    """\
    Modality-specific GNN encoder.

    Parameters
    ----------
    in_feat: int
        Dimension of input features.
    out_feat: int
        Dimension of output features.
    dropout: int
        Dropout probability of latent representations.
    act: Activation function. By default, we use ReLU.

    Returns
    -------
    Latent representation.

    """

    def __init__(self, in_feat, out_feat, dropout=0.0, act=F.relu):
        super(Encoder, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.dropout = dropout
        self.act = act

        self.weight = Parameter(torch.FloatTensor(self.in_feat, self.out_feat))

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, feat, adj):
        feat_embeding = torch.mm(feat, self.weight)
        x = torch.spmm(adj, feat_embeding)

        return feat_embeding, x


class Decoder(Module):
    """\
    Modality-specific GNN decoder.

    Parameters
    ----------
    in_feat: int
        Dimension of input features.
    out_feat: int
        Dimension of output features.
    dropout: int
        Dropout probability of latent representations.
    act: Activation function. By default, we use ReLU.

    Returns
    -------
    Reconstructed representation.

    """

    def __init__(self, in_feat, out_feat, dropout=0.0, act=F.relu):
        super(Decoder, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.dropout = dropout
        self.act = act

        self.weight = Parameter(torch.FloatTensor(self.in_feat, self.out_feat))

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, feat, adj):
        x = torch.mm(feat, self.weight)
        x = torch.spmm(adj, x)

        return x


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout_rate=0.5):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out = self.fc1(x)
        out = self.fc2(out)
        return out
