import torch
from torch import nn


class MultiScaleSurfaceFusion(nn.Module):
    """GeoSSF point-level equivariant fusion (Fig. 1B–C).

    Near reuses the eight nearest points without a distance cutoff.
    Mid and Far each allocate eight slots at [3, 5) and [5, 8) Å from Cα.
    The groups may overlap. Empty slots are masked. Scale embeddings label
    the tokens and contribute to the attention bias. The gated residual
    refines the pooled SurfFold representation before one-shot decoding.
    """

    def __init__(self, width, cutoff, shell_sizes=(8, 8), shells=((3.0, 5.0), (5.0, 8.0))):
        super().__init__()
        from models.TransAllAtom.xtrans_act import EPTLayer
        from models.utils import RadialBasis

        self.layer = EPTLayer(width, width, n_heads=8, layer_idx=0, efficient=False, vector_act="layernorm")
        self.radial = RadialBasis(num_radial=32, cutoff=cutoff)
        self.edge_type = nn.Embedding(3, 16)
        self.scale_token = nn.Embedding(3, width)
        self.scale_bias = nn.Embedding(3, 8)
        nn.init.zeros_(self.scale_token.weight)
        nn.init.zeros_(self.scale_bias.weight)
        self.bias = nn.Linear(32 + 16 + 8, 1)
        self.vector_scale = nn.Linear(width, width)
        self.gate = nn.Linear(2 * width, width)
        self.residual = nn.Linear(width, width)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.shells = tuple((float(lo), float(hi)) for lo, hi in shells)
        self.shell_sizes = tuple(int(k) for k in shell_sizes)

    @staticmethod
    def _shell_neighbors(dist, lo, hi, k):
        inside = (dist >= lo) & (dist < hi)
        order = dist.masked_fill(~inside, float("inf")).argsort(dim=1)
        count = inside.sum(dim=1, keepdim=True)
        base = torch.arange(k, device=dist.device).unsqueeze(0)
        # Distance-quantile picks when the shell is populated enough; otherwise
        # fall back to the nearest `count` points and mask the rest.
        ranks = torch.where(count >= k, base * (count - 1) // k, base)
        idx = order.gather(1, ranks.clamp(max=order.shape[1] - 1))
        return idx, base < count

    def forward(self, structure, surface, fused, ca, surface_xyz, indices):
        local_valid = (indices >= 0) & (indices < len(surface))
        pieces = [indices.masked_fill(~local_valid, 0)]
        valids = [local_valid]

        dist = torch.cdist(ca, surface_xyz)
        for (lo, hi), k in zip(self.shells, self.shell_sizes):
            idx, valid = self._shell_neighbors(dist, lo, hi, k)
            pieces.append(idx)
            valids.append(valid)
        idx = torch.cat(pieces, dim=1)
        valid = torch.cat(valids, dim=1)

        padded = idx.clamp(min=0, max=len(surface) - 1)
        neighbor_features = surface[padded].masked_fill(~valid.unsqueeze(-1), 0)
        offsets = (surface_xyz[padded] - ca.unsqueeze(1)).masked_fill(~valid.unsqueeze(-1), 0)

        scale_ids = torch.cat((
            torch.zeros(1 + indices.shape[1], dtype=torch.long, device=idx.device),
            torch.ones(self.shell_sizes[0], dtype=torch.long, device=idx.device),
            torch.full((self.shell_sizes[1],), 2, dtype=torch.long, device=idx.device),
        ))
        tokens = torch.cat((structure.unsqueeze(1), neighbor_features), dim=1)
        tokens = tokens + self.scale_token(scale_ids)
        coordinates = torch.cat((torch.zeros_like(ca).unsqueeze(1), offsets), dim=1)
        vectors = coordinates.unsqueeze(-1) * self.vector_scale(tokens).unsqueeze(-2)

        distances = (coordinates.unsqueeze(1) - coordinates.unsqueeze(2)).norm(dim=-1)
        token_index = torch.arange(tokens.shape[1], device=tokens.device)
        is_query = token_index == 0
        relation = (is_query.unsqueeze(0) != is_query.unsqueeze(1)).long()
        diagonal = token_index.unsqueeze(0) == token_index.unsqueeze(1)
        relation = relation.masked_fill(diagonal, 2)
        edge_features = self.edge_type(relation).expand(tokens.shape[0], -1, -1, -1)
        radial = self.radial(distances.flatten()).reshape(*distances.shape, -1)
        scale_pair = self.scale_bias(scale_ids).view(1, 1, -1, 8).expand(
            tokens.shape[0], tokens.shape[1], -1, -1)
        bias = self.bias(torch.cat((radial, edge_features, scale_pair), dim=-1)).squeeze(-1)

        # Block the query from attending to itself when it has a surface key.
        has_neighbors = valid.any(dim=1)
        query_self = is_query.unsqueeze(0) & is_query.unsqueeze(1)
        bias = bias.masked_fill(has_neighbors[:, None, None] & query_self, float("-inf"))
        mask = torch.cat((torch.ones_like(has_neighbors).unsqueeze(1), valid), dim=1)
        local, _ = self.layer(tokens, vectors, cached_info=(-distances, bias.unsqueeze(0).unsqueeze(2), mask))
        context = local[:, 0]
        gate = self.gate(torch.cat((structure, context), dim=-1)).sigmoid()
        return fused + has_neighbors.unsqueeze(-1) * gate * self.residual(context)


class GeometryFusionModel(nn.Module):
    """Apply the GeoSSF head between frozen SurfFold fusion and decoding."""

    def __init__(self, baseline, fusion):
        super().__init__()
        self.baseline = baseline
        self.fusion = fusion

    def train(self, mode=True):
        super().train(mode)
        self.baseline.eval()
        return self

    def forward(self, batch):
        with torch.no_grad():
            embeddings = self.baseline.get_embeddings(batch)
        # PyG stores the original NumPy index table in a list for a one-protein batch.
        indices = torch.as_tensor(batch.struc2surf[0], device=batch.coords_ca.device, dtype=torch.long)
        fused = self.fusion(
            embeddings["structure_representation"], embeddings["raw_surface_representation"],
            embeddings["fused_representation"], batch.coords_ca, batch.surface["xyz"], indices,
        )
        return self.baseline.decoder(fused)
