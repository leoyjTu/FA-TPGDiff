import torch

def pt_load(file_path, map_location=None):
    return torch.load(file_path, map_location=map_location)
