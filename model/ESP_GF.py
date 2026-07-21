import math
import torch


def sparse_to_tensor(coo, device):
    return torch.sparse_coo_tensor(
        torch.stack((torch.as_tensor(coo.row), torch.as_tensor(coo.col))),
        torch.as_tensor(coo.data, dtype=torch.float),
        coo.shape,
        device=device
    ).coalesce()


class ESP_GF(torch.nn.Module):
    def __init__(self, args, graph):
        super().__init__()
        self.N = 11
        self.graph = graph
        device = graph.device

        s = torch.as_tensor(graph.d_item, dtype=torch.float, device=device).pow(0.5 - args.a)

        R = sparse_to_tensor(graph.norm_adj.tocoo(), device)
        RT = R.t().coalesce()
        
        R.values().mul_(s[R.indices()[1]])
        RT.values().mul_((1.0 / s)[RT.indices()[0]])

        self.R = R
        self.RT = RT

        theta = math.pi * (torch.arange(self.N, device=device).view(1, -1) + 0.5) / self.N
        self.coeffs = (2.0 / self.N) * torch.sum(
            (torch.clamp((torch.cos(theta) + 1.0) / 2.0, min=1e-12).pow(args.t) * torch.cos(torch.arange(self.N, device=device).view(-1, 1) * theta)), 1
        )

    def forward(self, X):
        T_prev = X
        T_curr = 2.0 * torch.sparse.mm(self.RT, torch.sparse.mm(self.R, X)) - X
        res = 0.5 * self.coeffs[0] * T_prev + self.coeffs[1] * T_curr
        
        for k in range(2, self.N):
            T_next = 4.0 * torch.sparse.mm(self.RT, torch.sparse.mm(self.R, T_curr)) - 2.0 * T_curr - T_prev
            res += self.coeffs[k] * T_next
            T_prev, T_curr = T_curr, T_next
        return res

    @torch.no_grad()
    def predict(self, u):
        return self(sparse_to_tensor(self.graph.adj[u].tocoo(), self.graph.device).to_dense().T).T