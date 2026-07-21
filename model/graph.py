import numpy as np
from functools import cached_property
from scipy.sparse import csr_matrix, diags, bmat


class GraphData:
    def __init__(self, data):
        self.__dict__.update(data.__dict__)

    @cached_property
    def adj(self):
        return csr_matrix(
            (np.ones(len(self.train_data), dtype=bool), self.train_data.T),
            (self.user_num, self.item_num)
        )

    @cached_property
    def d_user(self):
        return self.adj.sum(1).A1

    @cached_property
    def d_item(self):
        return self.adj.sum(0).A1

    @cached_property
    def norm_adj(self):
        return diags(np.power(self.d_user, -0.5)) @ self.adj @ diags(np.power(self.d_item, -0.5))

    @cached_property
    def full_adj(self):
        return bmat([[csr_matrix((self.user_num, self.user_num)), self.adj], [self.adj.T, csr_matrix((self.item_num, self.item_num))]])
