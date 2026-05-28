import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureAttentionEncoder(nn.Module):
    """
    Feature-level attention encoder for one clinical feature group.

    Input:
        x: [batch_size, n_features]

    Output:
        group_embedding: [batch_size, out_dim]
        attention_weights: [batch_size, n_features]
    """

    def __init__(
        self,
        n_features,
        token_dim=32,
        hidden_dim=64,
        out_dim=64,
        dropout=0.1,
    ):
        super().__init__()

        self.n_features = n_features
        self.token_dim = token_dim

        # Learn one embedding vector per feature.
        self.feature_embeddings = nn.Parameter(
            torch.randn(n_features, token_dim) * 0.02
        )

        # Embed scalar feature values into token space.
        self.value_projection = nn.Linear(1, token_dim)

        # Attention score for each feature token.
        self.attention_net = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        # Final group-level representation.
        self.output_net = nn.Sequential(
            nn.Linear(token_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: [batch_size, n_features]
        batch_size, n_feats = x.shape

        if n_feats != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features, got {n_feats}"
            )

        value_tokens = self.value_projection(
            x.unsqueeze(-1)
        )

        feature_tokens = (
                value_tokens
                + self.feature_embeddings.unsqueeze(0)
        )

        scores = self.attention_net(
            feature_tokens
        ).squeeze(-1)

        attention_weights = F.softmax(
            scores,
            dim=1,
        )

        pooled = torch.sum(
            feature_tokens * attention_weights.unsqueeze(-1),
            dim=1,
        )

        group_embedding = self.output_net(pooled)

        return group_embedding, attention_weights