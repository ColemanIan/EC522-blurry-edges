"""
This script trains the global stage of the Blurry-Edges model.
The global stage is a transformer-based model that takes the initial parameter estimates
from the local stage for all patches in an image and refines them by considering the
global context of the entire image. This helps to enforce consistency across patches.
"""
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from data import ShapeDataset
from models import GlobalStage
from utils import get_args, set_seed, create_directory, DepthEtas, PostProcessGlobalBase, showCurve, PostProcessBase

class GlobalLoss(PostProcessGlobalBase):
    """
    Calculates the complex loss for the global stage training.
    This loss function is designed to enforce multiple consistency constraints across
    the image patches, refining the initial estimates from the local stage.
    It uses a sophisticated curriculum learning strategy, gradually increasing the
    weights (gammas) of different loss components over several phases of training.
    """
    def __init__(self, args, depthCal, device):
        """
        Initializes the GlobalLoss class.

        Args:
            args: Command-line arguments and configuration.
            depthCal (DepthEtas): An object for converting between depth and blur parameters ('etas').
            device: The torch device (CPU or CUDA) to run computations on.
        """
        super().__init__(args, device)
        self.dynamic_epoch = args.dynamic_epoch
        # Gamma ranges define the start and end weights for each loss component during curriculum learning phases.
        self.gamma_color_range = args.gamma_color
        self.gamma_color_cons_range = args.gamma_color_cons
        self.gamma_bndry_cons_range = args.gamma_bndry_cons
        self.gamma_smthns_range = args.gamma_smthns
        self.gamma_smthns_cons_range = args.gamma_smthns_cons
        self.gamma_bndry_loc_range = args.gamma_bndry_loc
        self.gamma_depth_range = args.gamma_depth
        self.gamma_idx = -1
        self.depthCal = depthCal

    def calculate_gamma(self, gamma_range, rate, order=1):
        """Calculates the current gamma value based on a range and a rate."""
        return gamma_range[0] + rate**order * (gamma_range[1] - gamma_range[0])

    def update_gamma(self, idx_update=True):
        """
        Updates the gamma weights for all loss components based on the current epoch.
        This implements a multi-stage curriculum learning strategy.
        - Stage 1: Focus on basic reconstruction and consistency.
        - Stage 2: Introduce and ramp up depth-related losses.
        This helps the model to learn progressively more complex relationships.

        Args:
            idx_update (bool): If True, increments the internal epoch counter.
        """
        if idx_update:
            self.gamma_idx += 1

        # Determine the current training phase and calculate the interpolation rate.
        if self.gamma_idx < self.dynamic_epoch[0]:
            rate = self.gamma_idx / (self.dynamic_epoch[0] - 1)
            case_disp_idx = 0 # Phase 1
        elif self.gamma_idx < self.dynamic_epoch[1]:
            rate = 1.0
            case_disp_idx = 0 # End of Phase 1
        elif self.gamma_idx < self.dynamic_epoch[2]:
            rate = (self.gamma_idx - self.dynamic_epoch[1]) / (self.dynamic_epoch[2] - self.dynamic_epoch[1] - 1)
            case_disp_idx = 1 # Phase 2
        else:
            rate = 1.0
            case_disp_idx = 1 # End of Phase 2

        # Update each gamma value based on the current phase and rate.
        self.gamma_color = self.calculate_gamma(self.gamma_color_range[0+case_disp_idx:2+case_disp_idx], rate)
        self.gamma_color_cons = self.calculate_gamma(self.gamma_color_cons_range[0+case_disp_idx:2+case_disp_idx], rate)
        self.gamma_bndry_cons = self.calculate_gamma(self.gamma_bndry_cons_range[0+case_disp_idx:2+case_disp_idx], rate)
        self.gamma_smthns = self.calculate_gamma(self.gamma_smthns_range[0+case_disp_idx:2+case_disp_idx], rate)
        self.gamma_smthns_cons = self.calculate_gamma(self.gamma_smthns_cons_range[0+case_disp_idx:2+case_disp_idx], rate)
        self.gamma_bndry_loc = self.calculate_gamma(self.gamma_bndry_loc_range[0+case_disp_idx:2+case_disp_idx], rate)
        self.gamma_depth = self.calculate_gamma(self.gamma_depth_range[0+case_disp_idx:2+case_disp_idx], rate)

    def final_gamma(self):
        """Sets all gamma weights to their final values, used for evaluation."""
        self.gamma_color = self.gamma_color_range[-1]
        self.gamma_color_cons = self.gamma_color_cons_range[-1]
        self.gamma_bndry_cons = self.gamma_bndry_cons_range[-1]
        self.gamma_smthns = self.gamma_smthns_range[-1]
        self.gamma_smthns_cons = self.gamma_smthns_cons_range[-1]
        self.gamma_bndry_loc = self.gamma_bndry_loc_range[-1]
        self.gamma_depth = self.gamma_depth_range[-1]

    def get_colors(self, wedges, img_patches):
        """Estimates foreground/background colors for each patch (least-squares)."""
        A = wedges.permute(0,5,6,1,3,4,2).reshape(self.batch_size, self.H_patches, self.W_patches, -1, 3)
        A_t = A.permute(0,1,2,4,3)
        y = img_patches.permute(0,5,6,1,3,4,2).reshape(self.batch_size, self.H_patches, self.W_patches, -1, 3)
        colors = torch.matmul(self.inverse_3by3(torch.matmul(A_t, A)+self.ridge), torch.matmul(A_t, y)).permute(0,4,3,1,2)
        return colors

    def get_patches(self, xy_angles, etas):
        """
        Reconstructs patches, boundaries, and depth maps from refined parameters.

        Args:
            xy_angles (torch.Tensor): Refined geometric parameters.
            etas (torch.Tensor): Refined blur parameters.

        Returns:
            tuple: Contains reconstructed patches, boundaries, depth map, and depth mask.
        """
        dists = self.params2dists(xy_angles)
        
        # Reconstruct patches for two depth hypotheses
        wedges1 = self.dists2indicators(dists, etas[:,:2,:,:])
        wedges2 = self.dists2indicators(dists, etas[:,2:,:,:])
        wedges = torch.cat([wedges1.unsqueeze(1), wedges2.unsqueeze(1)], dim=1)
        colors = self.get_colors(wedges, self.img_patches)
        patches1 = (wedges1.unsqueeze(1) * colors.unsqueeze(-3).unsqueeze(-3)).sum(dim=2)
        patches2 = (wedges2.unsqueeze(1) * colors.unsqueeze(-3).unsqueeze(-3)).sum(dim=2)
        patches = torch.cat([patches1.unsqueeze(1), patches2.unsqueeze(1)], dim=1)

        # Estimate boundary location
        dists_B = torch.where(dists[:,1,...] >= 0, dists[:,1,...], \
                              torch.where(torch.abs(dists[:,0,...])<torch.abs(dists[:,1,...]), torch.abs(dists[:,0,...]), torch.abs(dists[:,1,...])))
        local_boundaries = self.normalized_gaussian(dists_B)

        # Create depth map from etas
        depth_mask = (self.normalized_gaussian(dists[:,0,...]) > 0.5).to(torch.int32)
        depth_mask_temp = (self.normalized.gaussian(dists[:,1,...]) > 0.5).to(torch.int32) * 2
        depth_mask = torch.where((depth_mask_temp == 2) | (dists[:,1,...] >= 0), depth_mask_temp, depth_mask)
        depth_1 = self.depthCal.etas2depth(etas[:,0,:,:], etas[:,2,:,:])
        depth_2 = self.depthCal.etas2depth(etas[:,1,:,:], etas[:,3,:,:])
        depth_map = torch.where(depth_mask == 1, depth_1.unsqueeze(1).unsqueeze(1), \
                                torch.where(depth_mask == 2, depth_2.unsqueeze(1).unsqueeze(1), depth_mask))
        return patches, local_boundaries.unsqueeze(1), depth_map, depth_mask

    def get_color_consistency_term(self, patches):
        """Loss to enforce that reconstructed patches are consistent with the global image."""
        curr_global_image_patches = nn.Unfold(self.R, stride=self.stride)( \
            self.global_image.view(self.batch_size * 2, 3, self.H, self.W).detach()).view(self.batch_size, 2, 3, self.R, self.R, self.H_patches, self.W_patches)
        consistency = ((patches - curr_global_image_patches) ** 2).sum(2)
        return consistency

    def get_boundary_consistency_term(self, local_boundaries):
        """Loss to enforce that local boundaries are consistent with the global boundary map."""
        curr_global_boundaries_patches = nn.Unfold(self.R, stride=self.stride)( \
            self.global_bndry.detach()).view(self.batch_size, 1, self.R, self.R, self.H_patches, self.W_patches)
        consistency = ((local_boundaries - curr_global_boundaries_patches) ** 2).squeeze(1)
        return consistency

    def get_smoothness_term(self, patches, global_image_deri_gt):
        """
        Calculates two smoothness losses:
        1. smthns_error: Difference between patch derivatives and ground truth derivatives.
        2. smthns_cons_error: Difference between patch derivatives and derivatives of the current global image.
        """
        global_image_deri = self.get_image_derivative(self.global_image.view(self.batch_size * 2, 3, self.H, self.W).detach())
        curr_global_image_deri_patches = nn.Unfold(self.R-2, stride=self.stride)( \
            global_image_deri).view(self.batch_size, 2, 3, self.R-2, self.R-2, self.H_patches, self.W_patches)
        curr_global_image_deri_patches_gt = nn.Unfold(self.R-2, stride=self.stride)( \
            global_image_deri_gt.permute(0,1,4,2,3).view(self.batch_size * 2, 3, self.H-2, self.W-2)).view(self.batch_size, 2, 3, self.R-2, self.R-2, self.H_patches, self.W_patches)
        patches_deri = self.get_image_derivative(patches.permute(0,1,5,6,2,3,4).flatten(start_dim=0,end_dim=3)).view(self.batch_size, 2, self.H_patches, self.W_patches, 3, self.R-2, self.R-2).permute(0,1,4,5,6,2,3)
        smthns_error = ((patches_deri - curr_global_image_deri_patches_gt) ** 2).sum(2)
        smthns_cons_error = ((patches_deri - curr_global_image_deri_patches) ** 2).sum(2)
        return smthns_error, smthns_cons_error

    def get_boundary_localization_term(self, local_boundaries, bndry_dist):
        """Loss to penalize estimated boundaries that are far from the ground truth boundary."""
        curr_global_bndry_dist_patches = nn.Unfold(self.R, stride=self.stride)( \
            torch.log2(bndry_dist+1)).view(self.batch_size, 1, self.R, self.R, self.H_patches, self.W_patches)
        loc_error = ((curr_global_bndry_dist_patches * local_boundaries) ** 2).squeeze(1)
        return loc_error

    def get_depth_term(self, depth_map, bndry_depth, depth_mask):
        """Loss to enforce that the estimated depth map is consistent with the ground truth depth at boundaries."""
        curr_global_bndry_depth_patches = nn.Unfold(self.R, stride=self.stride)( \
            bndry_depth).view(self.batch_size, self.R, self.R, self.H_patches, self.W_patches)
        # Only calculate loss where we have valid ground truth depth and a valid estimate.
        mask = torch.where(curr_global_bndry_depth_patches == 0, torch.zeros_like(curr_global_bndry_depth_patches), \
                           torch.where(depth_mask == 0, torch.zeros_like(curr_global_bndry_depth_patches), torch.ones_like(curr_global_bndry_depth_patches)))
        depth_error = (((depth_map - curr_global_bndry_depth_patches) * mask) ** 2).sum() / mask.sum()
        return depth_error

    def get_loss(self, local_boundaries, patches, bndry_dist, deri, depth_map, bndry_depth, depth_mask):
        """Aggregates all the individual loss terms into a single loss value."""
        smthns_error, smthns_cons_error = self.get_smoothness_term(patches, deri)
        # The total loss is a weighted sum of all individual loss components.
        loss_per_patch = self.gamma_color * ((self.gt_img_patches - patches) ** 2).sum(2).mean() + \
                            self.gamma_color_cons * self.get_color_consistency_term(patches).mean() + \
                            self.gamma_bndry_cons * self.get_boundary_consistency_term(local_boundaries).mean() + \
                            self.gamma_smthns * smthns_error.mean() + \
                            self.gamma_smthns_cons * smthns_cons_error.mean() + \
                            self.gamma_bndry_loc * self.get_boundary_localization_term(local_boundaries, bndry_dist.unsqueeze(1)).mean() + \
                            self.gamma_depth * self.get_depth_term(depth_map, bndry_depth.unsqueeze(1), depth_mask)
        return loss_per_patch

    def split_restore_params(self, est):
        """Splits the estimated parameter tensor and denormalizes the values."""
        xy = est[:,:4,:,:] * 3
        angles = torch.remainder((est[:,4:8,:,:] + 1) * torch.pi, 2 * torch.pi)
        etas = self.params2etas(est[:,8:,:,:] + 0.5)
        return torch.cat([xy, angles], dim=1), etas

    def forward(self, est, img_ny, img_gt, bndry_dist, deri, bndry_depth):
        """
        The main forward pass for the loss calculation.
        It orchestrates the entire process from parameter estimation to final loss aggregation.
        """
        # Reshape and denormalize estimated parameters.
        est = est.permute(0,2,1).view(self.batch_size, 12, self.H_patches, self.W_patches)
        xy_angles, etas = self.split_restore_params(est)

        # Extract patches from input and ground truth images.
        self.img_patches = nn.Unfold(self.R, stride=self.stride)(img_ny.reshape(self.batch_size*2,self.H,self.W,3).permute(0,3,1,2)).view(self.batch_size, 2, 3, self.R, self.R, self.H_patches, self.W_patches)
        self.gt_img_patches = nn.Unfold(self.R, stride=self.stride)(img_gt.reshape(self.batch_size*2,self.H,self.W,3).permute(0,3,1,2)).view(self.batch_size, 2, 3, self.R, self.R, self.H_patches, self.W_patches)
        
        # Reconstruct patches, boundaries, and depth from refined parameters.
        patches, local_boundaries, depth_map, depth_mask = self.get_patches(xy_angles, etas)
        
        # Stitch local patches to form global image and boundary maps for consistency losses.
        self.global_image = self.local2global_color(patches)
        self.global_bndry = self.local2global_bndry(local_boundaries)
        
        # Calculate the final aggregated loss.
        loss = self.get_loss(local_boundaries, patches, bndry_dist, deri, depth_map, bndry_depth, depth_mask)
        return loss

def evaluateDataset(args, model, criteria, datasetloader, data_size):
    """
    Evaluates the global stage model on a given dataset.
    """
    model.eval()
    with torch.no_grad():
        total_loss = 0
        criteria.final_gamma() # Use final gamma weights for evaluation.
        for param, img_ny, img_gt, bndry_dist, deri, bndry_depth in datasetloader:
            # The input to the global model is the output of the local model ('param').
            est = model(param.permute(0,2,1,3).flatten(2,3))
            loss = criteria(est, img_ny, img_gt, bndry_dist, deri, bndry_depth)
            total_loss += loss.item()
        criteria.update_gamma(idx_update=False) # Reset gamma for next training epoch.
        num_batch = data_size // args.batch_size
        avg_total_loss = total_loss / num_batch
        return avg_total_loss

if __name__ == "__main__":
    
    args = get_args('global_train')
    
    # Set seed for reproducibility.
    set_seed(1898, deterministic=True)
    create_directory(args.log_path, overwrite=False)
    
    device = torch.device(args.cuda)
    
    # --- Dataset and DataLoader Setup ---
    # The dataset for the global stage provides the output of the local stage as input.
    dataset_train = ShapeDataset(device, data_path=args.data_path, train=True, mode='global')
    train_loader = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, drop_last=True)
    dataset_val = ShapeDataset(device, data_path=args.data_path, train=False, mode='global')
    val_loader = DataLoader(dataset_val, batch_size=args.batch_size, shuffle=False, drop_last=True)

    # --- Model, Optimizer, and Loss Setup ---
    estimator_global = GlobalStage(in_parameter_size=args.input_size, out_parameter_size=args.output_size, device=device).to(device)
    # Xavier initialization is a good default for transformer-like models.
    for p in estimator_global.parameters():
        if p.dim() > 1:
            nn.init.xavier_normal_(p)
    optimizer = torch.optim.AdamW(estimator_global.parameters(), lr=args.learning_rate)
    depthCal = DepthEtas(args, device)
    criteria = GlobalLoss(args, depthCal, device)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.975, patience=5, min_lr=args.learning_rate*0.5)

    # --- Training Loop ---
    lr_updated = 0
    best_avg_loss = np.inf
    best_epoch = 0
    avg_total_loss = np.zeros((args.epoch_num,), dtype=float)
    f = open(f'{args.log_path}/exp_global_stage_training.txt', 'wt')
    print('Arguments:', file=f, flush=True)
    for arg in vars(args):
        print(f'{arg:<20}: {getattr(args, arg)}', file=f, flush=True)
    print('\nTraining:', file=f, flush=True)
    print(f'{"Epoch":<10} {"Loss":<20} {"Scheduler patience":<20} {"Learning rate"}', file=f, flush=True)
    for epoch in tqdm(range(args.epoch_num)):
        criteria.update_gamma()
        estimator_global.train()
        for step, (param, _, img_gt, bndry_dist, deri, bndry_depth) in enumerate(train_loader):
            est = estimator_global(param.permute(0,2,1,3).flatten(2,3))
            optimizer.zero_grad()
            loss = criteria(est, img_gt, img_gt, bndry_dist, deri, bndry_depth)
            loss.backward()
            nn.utils.clip_grad_norm_(estimator_global.parameters(), max_norm=1, norm_type=2)
            optimizer.step()
        avg_total_loss[epoch] = evaluateDataset(args, estimator_global, criteria, val_loader, len(dataset_val))
        print(f'{epoch+1:<10} {avg_total_loss[epoch]:<20.10f} {scheduler.patience:<20} {optimizer.param_groups[0]["lr"]:.4e}', file=f, flush=True)
        if avg_total_loss[epoch] < best_avg_loss:
            best_avg_loss = avg_total_loss[epoch]
            torch.save(estimator_global.state_dict(), f'{args.model_path}/best_run_exp_global_stage.pth')
            best_epoch = epoch
        if epoch >= args.dynamic_epoch[1]:
            scheduler.step(avg_total_loss[epoch])
    np.save(f'{args.log_path}/loss_curve_exp_global_stage.npy', avg_total_loss)
    showCurve(args, avg_total_loss, 'loss_curve_exp_global_stage')
    print(f'\n-- Best epoch is the {best_epoch+1:d}th, with average loss of {best_avg_loss:.10f}.', file=f, flush=True)
    f.close()