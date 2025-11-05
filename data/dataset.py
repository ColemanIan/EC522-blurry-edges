"""
This script defines the PyTorch Dataset classes for loading the training and testing data.
These classes handle loading data from .npy files and preparing it for the models.
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset

class ShapeDataset(Dataset):
    """
    A PyTorch Dataset for loading the training and validation data.
    This dataset is versatile and can be configured to load data for different
    stages of the training pipeline ('local', 'global_pre', 'global').

    The data is expected to be pre-generated and stored in .npy files.
    'alpha' is a brightness/exposure factor, and the images are divided by it
    during loading to normalize them.
    """
    def __init__(self, device, data_path='.', train=False, mode='local'):
        """
        Initializes the ShapeDataset.

        Args:
            device (torch.device): The device to move the tensors to (e.g., 'cuda:0').
            data_path (str): The path to the directory containing the .npy data files.
            train (bool): If True, loads the training set. Otherwise, loads the validation set.
            mode (str): The mode of operation, which determines which data files to load.
                        - 'local': For training the local stage. Loads noisy patches, ground truth
                                   patches, boundary distances, and derivatives.
                        - 'global_pre': For a pre-calculation step before global training. Loads
                                        full noisy images.
                        - 'global': For training the global stage. Loads the output of the local
                                    stage ('input_param'), full images (noisy and ground truth),
                                    and various ground truth maps (derivatives, boundaries, depth).
        """
        partition = 'train' if train else 'val'
        self.mode = mode
        
        if self.mode == 'local':
            # --- Load data for the local stage ---
            img_ny = np.load(f'{data_path}/patches_ny_{partition}.npy') # Noisy patches
            img_gt = np.load(f'{data_path}/patches_gt_{partition}.npy') # Ground truth patches
            alpha = np.load(f'{data_path}/alphas_{partition}.npy') # Brightness factor
            bndry_dist = np.load(f'{data_path}/boundary_distances_{partition}.npy') # GT boundary distances
            deri = np.load(f'{data_path}/derivative_maps_{partition}.npy') # GT derivative maps
            
            # Convert numpy arrays to torch tensors
            self.img_gt = torch.from_numpy(img_gt).float()
            self.bndry_dist = torch.from_numpy(bndry_dist).float()
            # The derivative maps are smaller due to 'valid' convolution, so we crop the other maps to match.
            self.deri = torch.from_numpy(deri[:, 1:-1, 1:-1, :]).float()
            
        elif self.mode == 'global_pre':
            # --- Load data for global stage pre-calculation ---
            img_ny = np.load(f'{data_path}/images_ny_{partition}.npy')
            alpha = np.load(f'{data_path}/alphas_{partition}.npy')
            
        elif self.mode == 'global':
            # --- Load data for the global stage ---
            input_param = np.load(f'{data_path}/params_src_{partition}.npy') # Output from local stage
            img_ny = np.load(f'{data_path}/images_ny_{partition}.npy') # Full noisy images
            img_gt = np.load(f'{data_path}/images_gt_{partition}.npy') # Full GT images
            deri = np.load(f'{data_path}/derivative_maps_{partition}.npy') # Full GT derivatives
            bndry_dist = np.load(f'{data_path}/boundary_distances_{partition}.npy') # Full GT boundary distances
            bndry_depth = np.load(f'{data_path}/boundary_depths_{partition}.npy') # Full GT boundary depths
            alpha = np.load(f'{data_path}/alphas_{partition}.npy')
            
            # Convert numpy arrays to torch tensors
            self.input_param = torch.from_numpy(input_param).float()
            self.img_gt = torch.from_numpy(img_gt).float()
            self.deri = torch.from_numpy(deri[:, :, 1:-1, 1:-1, :]).float()
            self.bndry_dist = torch.from_numpy(bndry_dist).float()
            self.bndry_depth = torch.from_numpy(bndry_depth).float()
            
        self.img_ny = torch.from_numpy(img_ny).float()
        self.alpha = torch.from_numpy(alpha).float()
        self.device = device
        
    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return self.img_ny.shape[0]
    
    def __getitem__(self, idx):
        """
        Retrieves a single sample from the dataset at the given index.

        Args:
            idx (int): The index of the sample to retrieve.

        Returns:
            A tuple of tensors, depending on the mode.
        """
        # Move tensors to the specified device and normalize by alpha.
        img_ny = self.img_ny[idx, ...].to(self.device)
        alpha = self.alpha[idx].to(self.device)
        
        if self.mode == 'local':
            img_gt = self.img_gt[idx, ...].to(self.device)
            bndry_dist = self.bndry_dist[idx, ...].to(self.device)
            deri = self.deri[idx, ...].to(self.device)
            return img_ny/alpha, img_gt/alpha, bndry_dist, deri
        
        elif self.mode == 'global_pre':
            return img_ny/alpha
        
        elif self.mode == 'global':
            input_param = self.input_param[idx, ...].to(self.device)
            img_gt = self.img_gt[idx, ...].to(self.device)
            deri = self.deri[idx, ...].to(self.device)
            bndry_dist = self.bndry_dist[idx, ...].to(self.device)
            bndry_depth = self.bndry_depth[idx, ...].to(self.device)
            return input_param, img_ny/alpha, img_gt/alpha, bndry_dist, deri, bndry_depth
    
class TestDataset(Dataset):
    """
    A PyTorch Dataset for loading the test data.
    This is simpler than the training dataset as it only needs to load the
    noisy input images and the corresponding ground truth depth maps for evaluation.
    """
    def __init__(self, device, data_path='.'):
        """
        Initializes the TestDataset.

        Args:
            device (torch.device): The device to move the tensors to.
            data_path (str): The path to the directory containing the test .npy files.
        """
        ny_img = np.load(os.path.join(data_path, 'images_ny.npy'))
        depth_map = np.load(os.path.join(data_path, 'depth_maps.npy'))
        alpha = np.load(os.path.join(data_path, 'alphas.npy'))
        
        # Convert numpy arrays to torch tensors
        self.ny_img = torch.from_numpy(ny_img).float()
        self.depth_map = torch.from_numpy(depth_map).float()
        self.alpha = torch.from_numpy(alpha).float()
        self.device = device
        
    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return self.ny_img.shape[0]
    
    def __getitem__(self, idx):
        """
        Retrieves a single test sample from the dataset.

        Args:
            idx (int): The index of the sample to retrieve.

        Returns:
            A tuple containing the normalized noisy image and the ground truth depth map.
        """
        ny_img = self.ny_img[idx,...].to(self.device)
        depth_map = self.depth_map[idx,:,:].to(self.device)
        alpha = self.alpha[idx].to(self.device)
        return ny_img/alpha, depth_map
