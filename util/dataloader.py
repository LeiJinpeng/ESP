from os.path import join
from types import SimpleNamespace
from itertools import repeat, chain

import numpy as np
import torch


def load_data(path, device):
    user_coords = []
    item_coords = []
    user_item_lists = []

    with open(join(path, 'train.txt')) as f:
        for line in f:
            all_parts = np.fromstring(line, dtype=int, sep=' ')

            user_id, item_ids = all_parts[0], all_parts[1:]
            user_item_lists.append((user_id, item_ids))

            user_coords.append(repeat(user_id, len(item_ids)))
            item_coords.append(item_ids)

    user_coords = np.fromiter(chain.from_iterable(user_coords), dtype=int)
    item_coords = np.concatenate(item_coords)

    user_num = len(user_item_lists)
    item_num = item_coords.max() + 1

    train_data = np.column_stack((user_coords, item_coords))

    training_data = [None] * user_num
    for user_id, item_ids in user_item_lists:
        training_data[user_id] = torch.as_tensor(item_ids, device=device)

    test_set = [None] * user_num
    with open(join(path, 'test.txt')) as f:
        for line in f:
            u, *items = map(int, line.split())
            test_set[u] = set(items)

    return SimpleNamespace(
        training_data=training_data,
        train_data=train_data,
        test_set=test_set,
        user_num=user_num,
        item_num=item_num,
        device=device
    )
