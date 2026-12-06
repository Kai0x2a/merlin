import torch

# tiny tensors: many threads only add overhead (96-thread hosts were ~6x slower)
torch.set_num_threads(min(8, torch.get_num_threads()))
