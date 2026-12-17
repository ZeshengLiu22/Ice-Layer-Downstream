import dill
import numpy as np
from torch.optim.lr_scheduler import _LRScheduler
import torch
from tqdm import tqdm
import copy

def split_dataset(DATASET, SPLIT, SPLIT_FILE):
    splits = np.load(SPLIT_FILE)[SPLIT]

    shuffled_dataset = []
    for index in splits:
        shuffled_dataset.append(copy.deepcopy(DATASET[int(index)]))

    va_index = int(len(shuffled_dataset) * 0.6)
    te_index = int(len(shuffled_dataset) * 0.8)
    return shuffled_dataset[:va_index], shuffled_dataset[va_index:te_index], shuffled_dataset[te_index:]


def load_dill(path):
    with open(path, "rb") as dill_file:
        return dill.load(dill_file)

def rmse(preds, reals):
    return np.sqrt(np.mean((preds-reals)**2))
def rmse_dim(preds, reals, dim):
    return np.sqrt(np.mean((preds-reals)**2, axis=dim))


class PolyLR(_LRScheduler):
    def __init__(self, optimizer, max_iters, power=0.5, last_epoch=-1, min_lr=1e-6):
        self.power = power
        self.max_iters = max_iters
        self.min_lr = min_lr
        super(PolyLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        return [max(base_lr * (1 - self.last_epoch / self.max_iters) ** self.power, self.min_lr)
                for base_lr in self.base_lrs]
    
def save_model(model, args, SPLIT, accelerator):
    torch.save(accelerator.unwrap_model(model).state_dict(), args.EXPERIMENT_NAME + "/model_" + str(SPLIT) + ".pt")

# def normalize_dataset_zscore_acc(dataset, accelerator):
#     all_features = None
#     for graph_collection in tqdm(dataset, disable=not accelerator.is_local_main_process):
#         for graph in graph_collection:
#             if all_features is None:
#                 all_features = graph.x
#             else:
#                 all_features = torch.cat((all_features, graph.x), 0)

#     features_mean = torch.mean(all_features, dim=0)
#     features_std = torch.std(all_features, dim=0)

#     accelerator.print("Normalized means and stds:")
#     accelerator.print(features_mean)
#     accelerator.print(features_std)

#     for graph_collection in dataset:
#         for graph in graph_collection:
#             graph.x -= features_mean
#             graph.x /= features_std
#     return dataset