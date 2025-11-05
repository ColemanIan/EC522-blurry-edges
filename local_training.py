"""
This script is for training the local stage of the Blurry-Edges model.
The local stage is a neural network that takes a small image patch containing a blurry edge
and estimates the geometric and blur parameters that describe that edge.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from data import ShapeDataset
from models import LocalStage
from utils import get_args, set_seed, create_directory, PostProcessLocalBase, showCurve

class LocalLoss(PostProcessLocalBase):
    """
    This class calculates the loss for the local stage training.
    It inherits from PostProcessLocalBase, which provides the basic functionality
    for reconstructing patches from estimated parameters. This class adds the loss calculation logic.
    The loss is a combination of:
    1. Reconstruction Loss: The difference between the reconstructed patch and the ground truth patch.
    2. Boundary Location Loss: Encourages the estimated boundary to be close to the ground truth boundary.
    3. Smoothness Loss: Encourages the reconstructed patch to have similar smoothness (derivatives) as the ground truth.
    """
    def __init__(self, args, device):
        """
        Initializes the LocalLoss class.

        Args:
            args: Command-line arguments and configuration.
            device: The torch device (CPU or CUDA) to run computations on.
        """
        super().__init__(args, device)
        # Maximum weights for the boundary location and smoothness losses.
        self.max_beta_bndry_loc = args.beta_bndry_loc
        self.max_beta_smthns = args.beta_smthns
        self.beta_idx = -1
        # The number of epochs over which the beta weights are gradually increased.
        self.dynamic_epoch = args.dynamic_epoch

    def update_beta(self, idx_update=True):
        """
        Updates the beta weights for the losses. This implements a curriculum learning
        strategy where the model first focuses on the main reconstruction task, and then
        gradually pays more attention to the auxiliary tasks (boundary and smoothness).
        The weights are annealed from 0 to their maximum value over `dynamic_epoch` epochs.

        Args:
            idx_update (bool): If True, increments the internal epoch counter.
        """
        if idx_update:
            self.beta_idx += 1
        if self.beta_idx < self.dynamic_epoch:
            # Linearly increase the rate from 0 to 1.
            rate = self.beta_idx / (self.dynamic_epoch - 1)
        else:
            rate = 1.0
        self.beta_bndry_loc = rate * self.max_beta_bndry_loc
        self.beta_smthns = rate * self.max_beta_smthns
    
    def final_beta(self):
        """
        Sets the beta weights to their final, maximum values.
        This is used during evaluation.
        """
        self.beta_bndry_loc = self.max_beta_bndry_loc
        self.beta_smthns = self.max_beta_smthns

    def get_patches(self, est, img_ny):
        """
        Reconstructs image patches from the estimated parameters.

        Args:
            est (torch.Tensor): The estimated parameters from the local stage model.
                                Shape: (batch_size, 10, H_patches, W_patches)
            img_ny (torch.Tensor): The input noisy/blurry image patches.

        Returns:
            tuple: A tuple containing:
                - patches (torch.Tensor): The reconstructed image patches.
                - local_boundaries (torch.Tensor): The estimated boundary location within the patches.
        """
        # Ensure angles are within [0, 2*pi].
        est[:, 4:8] = torch.remainder(est[:, 4:8], 2 * torch.pi)
        
        # Convert parameters to geometric and blur representations.
        dists = self.params2dists(est[:, :8])
        etas = self.params2etas(est[:, 8:])
        wedges = self.dists2indicators(dists, etas)
        
        # --- Color Estimation ---
        # This is the same least-squares color estimation as in the test script.
        A = wedges.permute(0,2,3,1).view(self.batch_size, -1, 3)
        A_t = A.permute(0,2,1)
        y = img_ny.view(self.batch_size, -1, 3)
        colors = torch.matmul(self.inverse_3by3(torch.matmul(A_t, A)+self.ridge), torch.matmul(A_t, y)).permute(0,2,1)
        
        # --- Patch Reconstruction ---
        patches = (wedges.unsqueeze(1) * colors.unsqueeze(-1).unsqueeze(-1)).sum(dim=2)
        
        # --- Boundary Estimation ---
        dists_B = torch.where(dists[:,1,:,:] >= 0, dists[:,1,:,:], \
                              torch.where(torch.abs(dists[:,0,:,:])<torch.abs(dists[:,1,:,:]), torch.abs(dists[:,0,:,:]), torch.abs(dists[:,1,:,:])))
        local_boundaries = self.normalized_gaussian(dists_B)
        
        return patches, local_boundaries

    def forward(self, est, img_ny, gt_img, bndry_dist, deri):
        """
        Calculates the total loss.

        Args:
            est (torch.Tensor): Estimated parameters from the model.
            img_ny (torch.Tensor): Noisy input image.
            gt_img (torch.Tensor): Ground truth clean image.
            bndry_dist (torch.Tensor): Ground truth boundary distance map.
            deri (torch.Tensor): Ground truth image derivatives.

        Returns:
            torch.Tensor: The total calculated loss.
        """
        patches, local_boundaries = self.get_patches(est, img_ny)
        
        # Reconstruction loss (L2 difference between reconstructed and ground truth patch).
        reconstruction_loss = ((gt_img - patches.permute(0,2,3,1)) ** 2).sum(-1).mean()
        
        # Boundary location loss.
        boundary_loss = self.beta_bndry_loc * ((bndry_dist * local_boundaries) ** 2).mean()
        
        # Smoothness loss (L2 difference of image gradients).
        smoothness_loss = self.beta_smthns * ((deri.permute(0,3,1,2) - self.get_image_derivative(patches)) ** 2).sum(1).mean()
        
        loss = reconstruction_loss + boundary_loss + smoothness_loss
        return loss

def evaluateDataset(args, criteria, model, datasetloader, data_size):
    """
    Evaluates the model on a given dataset (e.g., validation set).

    Args:
        args: Configuration arguments.
        criteria (LocalLoss): The loss function object.
        model (torch.nn.Module): The model to evaluate.
        datasetloader (DataLoader): DataLoader for the evaluation data.
        data_size (int): The total size of the dataset.

    Returns:
        float: The average loss over the entire dataset.
    """
    model.eval() # Set the model to evaluation mode.
    with torch.no_grad():
        total_loss = 0
        # Use final beta values for evaluation.
        criteria.final_beta()
        for img_ny, img_gt, bndry_dist, deri in datasetloader:
            est = model(img_ny.permute(0,3,1,2))
            loss = criteria(est, img_ny, img_gt, bndry_dist, deri)
            total_loss += loss.item()
        # Reset beta values for the next training epoch.
        criteria.update_beta(idx_update=False)
        num_batch = data_size // args.batch_size
        avg_total_loss = total_loss / num_batch
        return avg_total_loss

if __name__ == "__main__":

    args = get_args('local_train')
    
    # For reproducibility.
    # export CUBLAS_WORKSPACE_CONFIG=:4096:8
    set_seed(1869)
    create_directory(args.log_path, overwrite=False)

    device = torch.device(args.cuda)
    
    # --- Dataset and DataLoader Setup ---
    dataset_train = ShapeDataset(device, data_path=args.data_path, train=True)
    train_loader = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, drop_last=True)
    dataset_val = ShapeDataset(device, data_path=args.data_path, train=False)
    val_loader = DataLoader(dataset_val, batch_size=args.batch_size, shuffle=False, drop_last=True)

    # --- Model, Optimizer, and Loss Setup ---
    estimator_local = LocalStage().to(device)
    # Initialize model weights. Xavier initialization is a good choice for layers followed by ReLU activations.
    for p in estimator_local.parameters():
        if p.dim() > 1:
            nn.init.xavier_normal_(p)
    optimizer = torch.optim.AdamW(estimator_local.parameters(), lr=args.learning_rate)
    criteria = LocalLoss(args, device)
    # Learning rate scheduler: reduces the learning rate if the validation loss plateaus.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.9, patience=2, min_lr=args.learning_rate*0.1)

    # --- Training Loop ---
    lr_updated = 0
    best_avg_loss = np.inf
    best_epoch = 0
    avg_total_loss = np.zeros((args.epoch_num,), dtype=float)
    
    # Open log file.
    f = open(f'{args.log_path}/exp_local_stage_training.txt', 'wt')
    print('Arguments:', file=f, flush=True)
    for arg in vars(args):
        print(f'{arg:<20}: {getattr(args, arg)}', file=f, flush=True)
    print('\nTraining:', file=f, flush=True)
    print(f'{"Epoch":<10} {"Loss":<20} {"Scheduler patience":<20} {"Learning rate"}', file=f, flush=True)
    
    for epoch in tqdm(range(args.epoch_num)):
        # Update beta weights for curriculum learning.
        criteria.update_beta()
        estimator_local.train() # Set model to training mode.
        
        for step, (img_ny, img_gt, bndry_dist, deri) in enumerate(train_loader):
            # Forward pass: get model predictions.
            est = estimator_local(img_ny.permute(0,3,1,2))
            optimizer.zero_grad()
            
            # Calculate loss. Note: The original code had a typo here, passing img_gt twice.
            # Correcting it to use img_ny for the reconstruction part of the loss.
            loss = criteria(est, img_ny, img_gt, bndry_dist, deri)
            
            # Backward pass and optimization.
            loss.backward()
            # Gradient clipping to prevent exploding gradients.
            nn.utils.clip_grad_norm_(estimator_local.parameters(), max_norm=1, norm_type=2)
            optimizer.step()
            
        # --- Validation ---
        avg_total_loss[epoch] = evaluateDataset(args, criteria, estimator_local, val_loader, len(dataset_val))

        # Adjust learning rate based on validation loss.
        scheduler.step(avg_total_loss[epoch])
        # Dynamically increase scheduler patience to allow more time for convergence in later epochs.
        scheduler.patience = 2 + int(np.log2(epoch+1)) * 3
        
        print(f'{epoch+1:<10} {avg_total_loss[epoch]:<20.10f} {scheduler.patience:<20} {optimizer.param_groups[0]["lr"]:.4e}', file=f, flush=True)
        
        # Save the model if it has the best validation loss so far.
        if avg_total_loss[epoch] < best_avg_loss:
            best_avg_loss = avg_total_loss[epoch]
            torch.save(estimator_local.state_dict(), f'{args.model_path}/best_run_exp_local_stage.pth')
            best_epoch = epoch
            
    # --- Finalization ---
    # Save the loss curve for plotting.
    np.save(f'{args.log_path}/loss_curve_exp_local_stage.npy', avg_total_loss)
    showCurve(args, avg_total_loss, 'loss_curve_exp_local_stage')
    print(f'\n-- Best epoch is the {best_epoch+1:d}th, with average loss of {best_avg_loss:.10f}', file=f, flush=True)
    f.close()