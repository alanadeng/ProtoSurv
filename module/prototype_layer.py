import torch
import torch.nn as nn
import torch.nn.functional as F

class PrototypeLayer(nn.Module):
    def __init__(self, n_prototypes, latent_dim, temperature=0.7):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(n_prototypes, latent_dim) * 0.05)
        self.temperature = temperature

    def forward(self, z):
        dist = torch.cdist(z, self.prototypes, p=2) ** 2
        membership = F.softmax(-dist / self.temperature, dim=1)
        proto_z = membership @ self.prototypes
        return membership, dist, proto_z

    def separation_loss(self):
        d = torch.cdist(self.prototypes, self.prototypes, p=2) ** 2
        K = d.shape[0]
        mask = 1 - torch.eye(K, device=d.device)
        return torch.exp(-d[mask.bool()]).mean()

    @staticmethod
    def entropy_loss(membership):
        return -(membership * torch.log(membership + 1e-8)).sum(dim=1).mean()
