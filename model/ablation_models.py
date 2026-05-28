import torch
import torch.nn as nn
import torch.nn.functional as F

from module.blocks import MLPBlock, ReconstructionHead
from module.prototype_layer import PrototypeLayer
from module.group_attention import FeatureAttentionEncoder


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class NoCrossGroupAttentionProtoSurv(nn.Module):
    def __init__(
        self,
        input_dims,
        latent_dim=32,
        group_hidden_dim=64,
        hidden_dim=128,
        n_prototypes=3,
        n_horizons=3,
        dropout=0.15,
        temperature=0.7,
    ):
        super().__init__()

        self.input_dims = input_dims
        self.group_names = list(input_dims.keys())

        self.group_encoders = nn.ModuleDict({
            g: FeatureAttentionEncoder(
                n_features=d,
                token_dim=group_hidden_dim,
                hidden_dim=hidden_dim,
                out_dim=group_hidden_dim,
                dropout=dropout,
            )
            for g, d in input_dims.items()
        })

        self.fusion = nn.Sequential(
            nn.Linear(group_hidden_dim * len(self.group_names), hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )

        self.prototype_layer = PrototypeLayer(
            n_prototypes=n_prototypes,
            latent_dim=latent_dim,
            temperature=temperature,
        )

        self.reconstruction_heads = nn.ModuleDict({
            g: ReconstructionHead(
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                out_dim=d,
                dropout=dropout,
            )
            for g, d in input_dims.items()
        })

        self.risk_head = nn.Sequential(
            nn.Linear(latent_dim * 2 + n_prototypes, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_horizons),
        )

        self.apply(init_weights)

    def encode(self, x_groups):
        hs = []
        feature_attention = {}

        for g in self.group_names:
            h_g, attn_g = self.group_encoders[g](x_groups[g])
            hs.append(h_g)
            feature_attention[g] = attn_g

        h = torch.cat(hs, dim=1)
        z = self.fusion(h)

        return z, feature_attention

    def forward(self, x_groups):
        z, feature_attention = self.encode(x_groups)

        membership, dist, proto_z = self.prototype_layer(z)

        logits = self.risk_head(
            torch.cat([z, proto_z, membership], dim=1)
        )

        recon = {
            g: self.reconstruction_heads[g](z)
            for g in self.group_names
        }

        return {
            "z": z,
            "membership": membership,
            "dist": dist,
            "proto_z": proto_z,
            "logits": logits,
            "risk": torch.sigmoid(logits),
            "recon": recon,
            "feature_attention": feature_attention,
        }


class NoFeatureAttentionProtoSurv(nn.Module):
    def __init__(
        self,
        input_dims,
        latent_dim=32,
        group_hidden_dim=64,
        hidden_dim=128,
        n_prototypes=3,
        n_horizons=3,
        dropout=0.15,
        temperature=0.7,
        n_attention_heads=4,
        n_attention_layers=2,
    ):
        super().__init__()

        self.input_dims = input_dims
        self.group_names = list(input_dims.keys())

        self.group_encoders = nn.ModuleDict({
            g: MLPBlock(
                in_dim=d,
                hidden_dim=group_hidden_dim,
                out_dim=group_hidden_dim,
                dropout=dropout,
            )
            for g, d in input_dims.items()
        })

        self.group_type_embeddings = nn.Parameter(
            torch.randn(1, len(self.group_names), group_hidden_dim) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=group_hidden_dim,
            nhead=n_attention_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.group_attention = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_attention_layers,
        )

        self.fusion = nn.Sequential(
            nn.Linear(group_hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )

        self.prototype_layer = PrototypeLayer(
            n_prototypes=n_prototypes,
            latent_dim=latent_dim,
            temperature=temperature,
        )

        self.reconstruction_heads = nn.ModuleDict({
            g: ReconstructionHead(
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                out_dim=d,
                dropout=dropout,
            )
            for g, d in input_dims.items()
        })

        self.risk_head = nn.Sequential(
            nn.Linear(latent_dim * 2 + n_prototypes, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_horizons),
        )

        self.apply(init_weights)

    def encode(self, x_groups):
        group_tokens = []

        for g in self.group_names:
            h_g = self.group_encoders[g](x_groups[g])
            group_tokens.append(h_g)

        tokens = torch.stack(group_tokens, dim=1)
        tokens = tokens + self.group_type_embeddings

        attended_tokens = self.group_attention(tokens)
        patient_embedding = attended_tokens.mean(dim=1)

        z = self.fusion(patient_embedding)

        return z

    def forward(self, x_groups):
        z = self.encode(x_groups)

        membership, dist, proto_z = self.prototype_layer(z)

        logits = self.risk_head(
            torch.cat([z, proto_z, membership], dim=1)
        )

        recon = {
            g: self.reconstruction_heads[g](z)
            for g in self.group_names
        }

        return {
            "z": z,
            "membership": membership,
            "dist": dist,
            "proto_z": proto_z,
            "logits": logits,
            "risk": torch.sigmoid(logits),
            "recon": recon,
            "feature_attention": None,
        }


class NoPrototypeSurv(nn.Module):
    def __init__(
        self,
        input_dims,
        latent_dim=32,
        group_hidden_dim=64,
        hidden_dim=128,
        n_horizons=3,
        dropout=0.15,
        n_attention_heads=4,
        n_attention_layers=2,
    ):
        super().__init__()

        self.input_dims = input_dims
        self.group_names = list(input_dims.keys())

        self.group_encoders = nn.ModuleDict({
            g: FeatureAttentionEncoder(
                n_features=d,
                token_dim=group_hidden_dim,
                hidden_dim=hidden_dim,
                out_dim=group_hidden_dim,
                dropout=dropout,
            )
            for g, d in input_dims.items()
        })

        self.group_type_embeddings = nn.Parameter(
            torch.randn(1, len(self.group_names), group_hidden_dim) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=group_hidden_dim,
            nhead=n_attention_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.group_attention = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_attention_layers,
        )

        self.fusion = nn.Sequential(
            nn.Linear(group_hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )

        self.reconstruction_heads = nn.ModuleDict({
            g: ReconstructionHead(
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                out_dim=d,
                dropout=dropout,
            )
            for g, d in input_dims.items()
        })

        self.risk_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_horizons),
        )

        self.apply(init_weights)

    def encode(self, x_groups):
        group_tokens = []
        feature_attention = {}

        for g in self.group_names:
            h_g, attn_g = self.group_encoders[g](x_groups[g])
            group_tokens.append(h_g)
            feature_attention[g] = attn_g

        tokens = torch.stack(group_tokens, dim=1)
        tokens = tokens + self.group_type_embeddings

        attended_tokens = self.group_attention(tokens)
        patient_embedding = attended_tokens.mean(dim=1)

        z = self.fusion(patient_embedding)

        return z, feature_attention

    def forward(self, x_groups):
        z, feature_attention = self.encode(x_groups)

        logits = self.risk_head(z)

        recon = {
            g: self.reconstruction_heads[g](z)
            for g in self.group_names
        }

        return {
            "z": z,
            "membership": None,
            "dist": None,
            "proto_z": None,
            "logits": logits,
            "risk": torch.sigmoid(logits),
            "recon": recon,
            "feature_attention": feature_attention,
        }


class SingleViewMLPSurv(nn.Module):
    def __init__(
        self,
        input_dims,
        latent_dim=32,
        hidden_dim=128,
        n_horizons=3,
        dropout=0.15,
    ):
        super().__init__()

        self.group_names = list(input_dims.keys())
        self.input_dim = sum(input_dims.values())

        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )

        self.reconstruction_heads = nn.ModuleDict({
            g: ReconstructionHead(
                latent_dim=latent_dim,
                hidden_dim=hidden_dim,
                out_dim=d,
                dropout=dropout,
            )
            for g, d in input_dims.items()
        })

        self.risk_head = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_horizons),
        )

        self.apply(init_weights)

    def encode(self, x_groups):
        x = torch.cat(
            [x_groups[g] for g in self.group_names],
            dim=1,
        )

        return self.encoder(x)

    def forward(self, x_groups):
        z = self.encode(x_groups)

        logits = self.risk_head(z)

        recon = {
            g: self.reconstruction_heads[g](z)
            for g in self.group_names
        }

        return {
            "z": z,
            "membership": None,
            "dist": None,
            "proto_z": None,
            "logits": logits,
            "risk": torch.sigmoid(logits),
            "recon": recon,
            "feature_attention": None,
        }


def masked_bce_loss(logits, y, mask):
    loss = F.binary_cross_entropy_with_logits(
        logits,
        y,
        reduction="none",
    )

    pos = (y * mask).sum(dim=0)
    neg = ((1 - y) * mask).sum(dim=0)

    pos_weight = neg / (pos + 1e-8)

    weights = torch.where(
        y == 1,
        pos_weight.unsqueeze(0),
        torch.ones_like(y),
    )

    weighted_loss = loss * mask * weights

    return weighted_loss.sum() / (
        (mask * weights).sum() + 1e-8
    )


def reconstruction_loss(recon, x_groups):
    return sum(
        F.mse_loss(recon[g], x_groups[g])
        for g in x_groups
    ) / len(x_groups)


def prototype_compactness_loss(membership, dist):
    if membership is None or dist is None:
        return torch.tensor(0.0)

    return (membership * dist).sum(dim=1).mean()


def prototype_balance_loss(membership):
    """
    Encourage all prototypes to be used across a batch.
    This is ablated by skipping this term in No_Prototype_Balance_Loss.
    """
    if membership is None:
        return torch.tensor(0.0)

    mean_membership = membership.mean(dim=0)

    target = torch.full_like(
        mean_membership,
        1.0 / membership.shape[1],
    )

    return F.mse_loss(
        mean_membership,
        target,
    )