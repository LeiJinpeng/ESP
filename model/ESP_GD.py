import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.nn.functional import normalize, log_softmax


def info_nce(view1, view2, tau):
    return -log_softmax(normalize(view1) @ normalize(view2).T / tau, 1).diag().mean()


class ESP_GD(nn.Module):
    def __init__(self, args, graph):
        super().__init__()
        self.graph = graph
        self.t = args.t
        self.a = args.a

        emb = nn.Parameter(torch.empty(
            graph.user_num + graph.item_num,
            args.embedding_size,
            device=graph.device
        ))
        nn.init.xavier_normal_(emb)
        self.user_emb = emb[:graph.user_num]
        self.item_emb = emb[-graph.item_num:]
        self.optimizer = torch.optim.Adam([emb])
        self.data_loader = DataLoader(
            torch.as_tensor(graph.train_data, device=graph.device),
            args.batch_size,
            shuffle=True
        )
        self._compute_norm()

    def _compute_norm(self):
        full_adj = self.graph.full_adj
        n_nodes = self.graph.user_num + self.graph.item_num

        deg = np.array(full_adj.sum(0)).ravel()
        result = (1 - self.a) * np.ones(n_nodes)
        term = np.ones(n_nodes)

        for i in range(100):
            term = (full_adj @ (term / deg)) / np.sqrt(deg)
            term = term / term.max()
            result = result + (self.a ** (i + 1)) * term

        self.norm = torch.from_numpy(result).float().to(self.graph.device)

    def forward(self, batch):
        user_idx, item_idx = batch.T
        return info_nce(self.item_emb[item_idx], self.user_emb[user_idx], self.t)

    def train_epoch(self):
        for batch in self.data_loader:
            self.optimizer.zero_grad()
            self(batch).backward()
            self.optimizer.step()

    @torch.no_grad()
    def predict(self, u):
        return self.user_emb[u] @ normalize(self.item_emb).T * self.norm[self.graph.user_num:]
