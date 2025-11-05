"""
This script is for testing the Blurry-Edges model on large-resolution images.
It processes large images by dividing them into smaller blocks, running the model on each block,
and then stitching the results back together to form a full-resolution depth map and other outputs.
"""
import numpy as np
import os
import cv2
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from data import TestDataset
from models import LocalStage, GlobalStage
from utils import get_args, DepthEtas, PostProcessGlobalBase, Visualizer, eval_depth

class PostProcess(PostProcessGlobalBase):
    """
    Handles the post-processing of the model's output to reconstruct image patches,
    depth maps, and boundaries from the estimated parameters. This version is tailored
    for handling the outputs of the global stage on large images.
    """
    def __init__(self, args, depthCal, device):
        """
        Initializes the PostProcess class.

        Args:
            args: Command-line arguments and configuration.
            depthCal (DepthEtas): An object for converting between depth and blur parameters ('etas').
            device: The torch device (CPU or CUDA) to run computations on.
        """
        super().__init__(args, device)
        self.depthCal = depthCal
        # rho_prime is a parameter used for refocusing blur calculation.
        self.rho_prime = args.rho_prime
    
    def get_colors(self, wedges, img_patches, colors_only):
        """
        Estimates the colors of the foreground and background regions within image patches.

        This is done by solving a linear least-squares problem for each patch: A * x = y,
        where 'A' (wedges) represents the geometric properties (occlusion indicators) of the
        blurry edge, 'y' (img_patches) is the observed pixel values, and 'x' (colors) is the
        unknown foreground and background colors we want to find.

        Args:
            wedges: A tensor representing the occlusion indicators for each pixel in each patch.
            img_patches: The raw pixel values of the input image patches.
            colors_only (bool): If True, the processing is done for the local stage output,
                                which handles two sets of patches (for each image in a pair) separately.
                                If False, it's for the global stage, which handles one set of patches.

        Returns:
            torch.Tensor: The estimated foreground and background colors for each patch.
        """
        if colors_only:
            # Reshape for local stage: (batch_size * 2, H_patches, W_patches, num_pixels, 3)
            A = wedges.permute(0,4,5,2,3,1).reshape(self.batch_size * 2, self.H_patches, self.W_patches, -1, 3)
            y = img_patches.permute(0,4,5,2,3,1).reshape(self.batch_size * 2, self.H_patches, self.W_patches, -1, 3)
        else:
            # Reshape for global stage: (batch_size, H_patches, W_patches, num_pixels, 3)
            A = wedges.permute(0,5,6,1,3,4,2).reshape(self.batch_size, self.H_patches, self.W_patches, -1, 3)
            y = img_patches.permute(0,5,6,1,3,4,2).reshape(self.batch_size, self.H_patches, self.W_patches, -1, 3)
        
        A_t = A.permute(0,1,2,4,3) # Transpose of A
        # Solve (A_t * A + ridge_identity) * x = A_t * y for x.
        # A small ridge term is added for numerical stability when inverting the matrix.
        colors = torch.matmul(self.inverse_3by3(torch.matmul(A_t, A)+self.ridge), torch.matmul(A_t, y)).permute(0,4,3,1,2)
        return colors

    def get_patches(self, xy_angles, etas, colors_only):
        """
        Reconstructs image patches, depth maps, and other outputs from estimated parameters.

        This is the core of the post-processing. It takes the geometric parameters (xy_angles)
        and blur parameters (etas) and uses them to generate various outputs.

        Args:
            xy_angles (torch.Tensor): Estimated geometric parameters of the edge (position and orientation).
            etas (torch.Tensor): Estimated blur parameters, which are related to depth.
            colors_only (bool): Flag to indicate if only colors should be computed (for local stage).

        Returns:
            If colors_only is True:
                torch.Tensor: Estimated colors.
            If colors_only is False:
                tuple: A tuple containing:
                    - patches (torch.Tensor): Reconstructed image patches.
                    - patches_shpd (torch.Tensor): "Sharpened" patches, rendered with minimal blur.
                    - patches_refoc (torch.Tensor): "Refocused" patches, rendered with a different blur.
                    - local_boundaries (torch.Tensor): Estimated boundary location within patches.
                    - depth_map (torch.Tensor): Estimated depth map for the patches.
                    - depth_mask (torch.Tensor): Mask indicating which depth layer is dominant.
        """
        # Convert line parameters (xy_angles) to signed distances for each pixel from the edge.
        dists = self.params2dists(xy_angles)
        if colors_only:
            # For the local stage, we only need to estimate colors.
            wedges = self.dists2indicators(dists, etas)
            colors = self.get_colors(wedges, self.img_patches, colors_only)
        else:
            # For the global stage, we reconstruct full patches and depth.
            # Split etas for the two potential depth layers.
            wedges1 = self.dists2indicators(dists, etas[:,:2,:,:])
            wedges2 = self.dists2indicators(dists, etas[:,2:,:,:])
            wedges = torch.cat([wedges1.unsqueeze(1), wedges2.unsqueeze(1)], dim=1)
            
            # Estimate colors using the combined wedges.
            colors = self.get_colors(wedges, self.img_patches, colors_only)
            
            # Reconstruct patches for each depth hypothesis.
            patches1 = (wedges1.unsqueeze(1) * colors.unsqueeze(-3).unsqueeze(-3)).sum(dim=2)
            patches2 = (wedges2.unsqueeze(1) * colors.unsqueeze(-3).unsqueeze(-3)).sum(dim=2)
            patches = torch.cat([patches1.unsqueeze(1), patches2.unsqueeze(1)], dim=1)

            # --- Depth Map and Mask Creation ---
            # Create a mask to decide which of the two depth hypotheses to use for each pixel.
            # A pixel is assigned to layer 1 if it's on one side of the edge (normalized_gaussian > 0.5).
            depth_mask = (self.normalized_gaussian(dists[:,0,...]) > 0.5).to(torch.int32)
            # It's assigned to layer 2 if it's on the other side.
            depth_mask_temp = (self.normalized_gaussian(dists[:,1,...]) > 0.5).to(torch.int32) * 2
            # Combine the masks.
            depth_mask = torch.where((depth_mask_temp == 2) | (dists[:,1,...] >= 0), depth_mask_temp, depth_mask)
            
            # Convert blur parameters (etas) to actual depth values.
            depth_1 = self.depthCal.etas2depth(etas[:,0,:,:], etas[:,2,:,:])
            depth_2 = self.depthCal.etas2depth(etas[:,1,:,:], etas[:,3,:,:])
            
            # Create the final depth map for the patch using the mask.
            depth_map = torch.where(depth_mask == 1, depth_1.unsqueeze(1).unsqueeze(1), \
                                    torch.where(depth_mask == 2, depth_2.unsqueeze(1).unsqueeze(1), depth_mask))
        
            # --- Boundary and Special Patch Rendering ---
            # Estimate the position of the boundary within the patch.
            dists_B = torch.where(dists[:,1,...] >= 0, dists[:,1,...], \
                                  torch.where(torch.abs(dists[:,0,...])<torch.abs(dists[:,1,...]), torch.abs(dists[:,0,...]), torch.abs(dists[:,1,...])))
            local_boundaries = self.normalized_gaussian(dists_B)
            
            # Render "sharpened" patches with a very small blur (eta ~ 1e-4) to visualize the scene as if it were perfectly in focus.
            wedges_shpd = self.dists2indicators(dists, torch.ones_like(etas[:,:2,:,:])*1e-4)
            patches_shpd = (wedges_shpd.unsqueeze(1) * colors.unsqueeze(-3).unsqueeze(-3)).sum(dim=2)

            # Render "refocused" patches. This simulates the appearance of the scene if the camera were focused at a different depth.
            # This is useful for validating the estimated depth and blur.
            sigmas_refoc_1_all = self.depthCal.depth2sigma(depth_1, self.rho_prime)
            sigmas_refoc_2_all = self.depthCal.depth2sigma(depth_2, self.rho_prime)
            sigmas_refoc_1 = torch.where((depth_mask == 1).sum(dim=(1,2)) > 0, sigmas_refoc_1_all, \
                                        torch.ones_like(sigmas_refoc_1_all)*1e-4)
            sigmas_refoc_2 = torch.where((depth_mask == 2).sum(dim=(1,2)) > 0, sigmas_refoc_2_all, \
                                        torch.ones_like(sigmas_refoc_2_all)*1e-4)
            sigmas_refoc = torch.cat([sigmas_refoc_1.unsqueeze(1), sigmas_refoc_2.unsqueeze(1)], dim=1)
            wedges_refoc = self.dists2indicators(dists, sigmas_refoc)
            patches_refoc = (wedges_refoc.unsqueeze(1) * colors.unsqueeze(-3).unsqueeze(-3)).sum(dim=2)

        if colors_only:
            return colors
        else:
            return patches, patches_shpd, patches_refoc, local_boundaries.unsqueeze(1), depth_map, depth_mask

    def forward(self, est, ny_pat, colors_only=True):
        """
        Forward pass for the post-processing module.

        Args:
            est (torch.Tensor): The estimated parameters from the model.
            ny_pat (torch.Tensor): The input noisy/blurry image patches.
            colors_only (bool): If True, performs processing for the local stage.
                                If False, performs processing for the global stage.

        Returns:
            The outputs from get_patches.
        """
        if colors_only:
            # Reshape for local stage.
            est = est.permute(0,2,1).view(self.batch_size*2, 10, self.H_patches, self.W_patches)
            self.img_patches = ny_pat
        else:
            # Reshape for global stage.
            est = est.permute(0,2,1).view(self.batch_size, 12, self.H_patches, self.W_patches)
            self.img_patches = ny_pat.unsqueeze(0)
        
        # Extract geometric (xy_angles) and blur (etas) parameters.
        xy_angles = est[:,:8,:,:]
        etas = self.params2etas(est[:,8:,:,:])
        
        if colors_only:
            colors = self.get_patches(xy_angles, etas, colors_only)
            return colors
        else:
            patches, patches_shpd, patches_refoc, local_boundaries, depth_map, depth_mask = self.get_patches(xy_angles, etas, colors_only)
            return patches, patches_shpd, patches_refoc, local_boundaries, depth_map, depth_mask

def local2global_color(args, num_patches, patches, pair=True):
    """
    Stitches local color patches back into a full-resolution image.

    It uses `torch.nn.Fold` to perform the inverse of the patch extraction (`Unfold`).
    The final image is normalized by the number of patches that contributed to each pixel
    to average the overlapping regions.

    Args:
        args: Configuration arguments.
        num_patches (torch.Tensor): A map indicating how many patches overlap at each pixel.
        patches (torch.Tensor): The reconstructed color patches.
        pair (bool): If True, assumes the patches are for a pair of images.

    Returns:
        np.ndarray: The final reconstructed full-resolution color image(s).
    """
    if pair:
        return (torch.nn.Fold(output_size=[args.big_img_size[0], args.big_img_size[1]], kernel_size=args.R, stride=args.stride)(
                patches.view(args.batch_size*2, 3*args.R**2, -1)).view(args.batch_size, 2, 3, args.big_img_size[0], args.big_img_size[1]) / \
                num_patches.unsqueeze(0).unsqueeze(0).unsqueeze(0)).detach().cpu().numpy()
    else:
        return (torch.nn.Fold(output_size=[args.big_img_size[0], args.big_img_size[1]], kernel_size=args.R, stride=args.stride)(
                patches.view(args.batch_size, 3*args.R**2, -1)).view(args.batch_size, 3, args.big_img_size[0], args.big_img_size[1]) / \
                num_patches.unsqueeze(0).unsqueeze(0)).detach().cpu().numpy()

def local2global_bndry(args, num_patches, bndry_patches):
    """
    Stitches local boundary patches back into a full-resolution boundary map.

    Args:
        args: Configuration arguments.
        num_patches (torch.Tensor): A map indicating how many patches overlap at each pixel.
        bndry_patches (torch.Tensor): The local boundary patches.

    Returns:
        np.ndarray: The final reconstructed full-resolution boundary map.
    """
    return (torch.nn.Fold(output_size=[args.big_img_size[0], args.big_img_size[1]], kernel_size=args.R, stride=args.stride)(
            bndry_patches.view(args.batch_size, args.R**2, -1)).view(args.batch_size, 1, args.big_img_size[0], args.big_img_size[1]) / \
            num_patches.unsqueeze(0).unsqueeze(0)).detach().cpu().numpy()

def local2global_depth(args, H_patches, W_patches, num_patches, depth_map, depth_mask):
    """
    Stitches local depth patches back into a full-resolution depth map.
    Also computes a confidence map based on patch overlap.

    Args:
        args: Configuration arguments.
        H_patches (int): Number of patches vertically.
        W_patches (int): Number of patches horizontally.
        num_patches (torch.Tensor): A map indicating how many patches overlap at each pixel.
        depth_map (torch.Tensor): The local depth map patches.
        depth_mask (torch.Tensor): The local depth masks.

    Returns:
        tuple: A tuple containing:
            - np.ndarray: The final reconstructed full-resolution depth map.
            - np.ndarray: The confidence map.
    """
    # Calculate how many patches contributed a valid depth estimate for each pixel.
    num_depth_patches = torch.nn.Fold(output_size=[args.big_img_size[0], args.big_img_size[1]], kernel_size=args.R, stride=args.stride)(
                        (depth_mask.view(args.batch_size,args.R**2,H_patches*W_patches) > 0).to(torch.float32)).view(args.batch_size, args.big_img_size[0], args.big_img_size[1])
    
    # Confidence is the ratio of patches with valid depth to the total number of overlapping patches.
    confidence_map = num_depth_patches / num_patches.unsqueeze(0)
    
    # Fold the depth patches into a full image, averaging the values in overlapping regions.
    depth_map = torch.nn.Fold(output_size=[args.big_img_size[0], args.big_img_size[1]], kernel_size=args.R, stride=args.stride)(
                depth_map.view(args.batch_size, args.R**2, -1)).view(args.batch_size, args.big_img_size[0], args.big_img_size[1]) / \
                torch.where(num_depth_patches > 0, num_depth_patches, torch.ones_like(num_depth_patches))
    return depth_map.detach().cpu().numpy(), confidence_map.detach().cpu().numpy()

def depth_estimator(args, local_module, global_module, helper, visualizer, datasetloader):
    """
    Main function for estimating depth from large images.

    It processes a large image by dividing it into overlapping blocks. For each block,
    it runs the local and global stages of the model and then stitches the results
    back together. This block-based processing allows the model to handle images of
    arbitrary size without running out of memory.

    Args:
        args: Configuration arguments.
        local_module (torch.nn.Module): The trained local stage model.
        global_module (torch.nn.Module): The trained global stage model.
        helper (PostProcess): The post-processing helper object.
        visualizer (Visualizer): Helper for saving output images.
        datasetloader (DataLoader): DataLoader for the test dataset.
    """
    total_delta1, total_delta2, total_delta3, total_RMSE, total_AbsRel = 0, 0, 0, 0, 0
    total_running_time = 0
    
    # --- Block processing setup ---
    # The stride for moving the processing window (block) across the large image.
    # It's calculated to ensure overlap between blocks to avoid seams.
    block_stride = tuple((np.array(args.img_size) - args.R + args.stride - args.stride*args.n_margin_patch*2).astype(np.int64))
    # Number of blocks needed to cover the whole image.
    n_block = tuple(np.ceil((np.array(args.big_img_size) - args.R  - args.stride*args.n_margin_patch*2 + args.stride) / np.array(block_stride)).astype(np.int64))

    # Total number of patches in the full large image.
    H_patches = int(np.floor((args.big_img_size[0] - args.R) / args.stride) + 1)
    W_patches = int(np.floor((args.big_img_size[1] - args.R) / args.stride) + 1)
    
    # `num_patches` is a map that counts how many patches overlap at each pixel location.
    # This is crucial for correctly averaging the results from overlapping patches later.
    num_patches = torch.nn.Fold(output_size=[args.big_img_size[0], args.big_img_size[1]],
                                kernel_size=args.R,
                                stride=args.stride)(torch.ones(1, args.R**2,
                                                                H_patches * W_patches,
                                                                device=helper.device)).view(*args.big_img_size)

    if not os.path.exists(f'{args.log_path}/visualizations_big/'):
        os.makedirs(f'{args.log_path}/visualizations_big/')

    with torch.no_grad():
        for j, (img_ny, gt_depth) in enumerate(datasetloader):
            print(f'Image pair #{j}:')
            start_time = time.time()

            # --- Block-wise processing loop ---
            # Extract overlapping blocks from the large image using Unfold.
            blocks = nn.Unfold(args.img_size, stride=block_stride)(img_ny.flatten(0,1).permute(0,3,1,2)).view(2, 3, *args.img_size, *n_block)
            
            # Tensors to store the results from all blocks before stitching.
            full_patches = torch.zeros((2, 3, args.R, args.R, H_patches,  W_patches)).to(helper.device)
            full_patches_shpd = torch.zeros((3, args.R, args.R, H_patches,  W_patches)).to(helper.device)
            full_patches_refoc = torch.zeros((3, args.R, args.R, H_patches,  W_patches)).to(helper.device)
            full_local_boundaries = torch.zeros((args.R, args.R, H_patches,  W_patches)).to(helper.device)
            full_depth_map = torch.zeros((args.R, args.R, H_patches,  W_patches)).to(helper.device)
            full_depth_mask = torch.zeros((args.R, args.R, H_patches,  W_patches)).to(helper.device)
            
            # Iterate over each block of the large image.
            for i_v in range(n_block[0]): # Vertical blocks
                for i_h in range(n_block[1]): # Horizontal blocks
                    # Get the current block.
                    t_img = blocks[..., i_v, i_h]
                    
                    # --- Local Stage ---
                    # Extract patches from the current block.
                    img_patches = nn.Unfold(args.R, stride=args.stride)(t_img).view(2, 3, args.R, args.R, helper.H_patches, helper.W_patches)
                    vec = img_patches.permute(0,4,5,1,2,3).reshape(2*helper.H_patches*helper.W_patches, 3, args.R, args.R)
                    # Run the local model to get initial parameter estimates.
                    params_est = local_module(vec.to(torch.float32))
                    params = params_est.view(2, helper.H_patches, helper.W_patches, 10).flatten(start_dim=1,end_dim=2).detach()
                    
                    # Post-process local stage output to get colors.
                    xy = params[..., :4]
                    angles = torch.remainder(params[..., 4:8], 2 * torch.pi)
                    etas_coef = params[..., 8:]
                    params = torch.cat([xy, angles, etas_coef], dim=-1)
                    colors = helper(params, img_patches, colors_only=True).flatten(start_dim=3,end_dim=4).flatten(start_dim=1,end_dim=2).permute(0,2,1)
                    
                    # --- Global Stage ---
                    # Prepare input for the global model by concatenating geometric params, blur params, and estimated colors.
                    # These are normalized to be in a suitable range for the network.
                    pm = torch.cat([xy / 3, \
                                    (angles - torch.pi) / torch.pi, \
                                    etas_coef - 0.5, \
                                    (colors - 0.5) * 2], dim=-1).unsqueeze(0).permute(0,2,1,3).flatten(2,3)

                    # Run the global model to refine the parameters.
                    params = global_module(pm)
                    
                    # Denormalize the refined parameters.
                    xy = params[:, :, :4] * 3
                    angles = torch.remainder((params[:, :, 4:8] + 1) * torch.pi, 2 * torch.pi)
                    etas_coef = params[:, :, 8:] + 0.5
                    est = torch.cat([xy, angles, etas_coef], dim=-1)

                    # --- Final Reconstruction ---
                    # Use the refined parameters to generate final patches, depth, etc.
                    patches, patches_shpd, patches_refoc, local_boundaries, depth_map, depth_mask = helper(est, img_patches, colors_only=False)
                    
                    # --- Stitching Logic ---
                    # This part is complex. It carefully places the results from the current block
                    # into the full-sized result tensors. It handles the margins/overlaps between
                    # blocks to create a seamless final output. `n_margin_patch` defines the size of this overlap.
                    v_s = 1 if i_v == 0 else 0 # is it the first vertical block?
                    v_e = 1 if i_v == n_block[0]-1 else 0 # is it the last vertical block?
                    h_s = 1 if i_h == 0 else 0 # is it the first horizontal block?
                    h_e = 1 if i_h == n_block[1]-1 else 0 # is it the last horizontal block?
                    
                    # Global indices (for the full image).
                    V_s = i_v*(helper.H_patches-2*args.n_margin_patch)+(1-v_s)*args.n_margin_patch
                    V_e = (i_v+1)*(helper.H_patches-2*args.n_margin_patch)+(1+v_e)*args.n_margin_patch
                    H_s = i_h*(helper.W_patches-2*args.n_margin_patch)+(1-h_s)*args.n_margin_patch
                    H_e = (i_h+1)*(helper.W_patches-2*args.n_margin_patch)+(1+h_e)*args.n_margin_patch
                    
                    # Local indices (within the current block).
                    V_s_l = (1-v_s)*args.n_margin_patch
                    V_e_l = (v_e-1)*args.n_margin_patch+helper.H_patches
                    H_s_l = (1-h_s)*args.n_margin_patch
                    H_e_l = (h_e-1)*args.n_margin_patch+helper.W_patches
                    
                    # Copy the valid part of the block's results into the full tensors.
                    full_patches[:,:,:,:,V_s:V_e,H_s:H_e] = patches.clone()[0,:,:,:,:,V_s_l:V_e_l,H_s_l:H_e_l]
                    full_patches_shpd[:,:,:,V_s:V_e,H_s:H_e] = patches_shpd.clone()[0,:,:,:,V_s_l:V_e_l,H_s_l:H_e_l]
                    full_patches_refoc[:,:,:,V_s:V_e,H_s:H_e] = patches_refoc.clone()[0,:,:,:,V_s_l:V_e_l,H_s_l:H_e_l]
                    full_local_boundaries[:,:,V_s:V_e,H_s:H_e] = local_boundaries.clone()[0,0,:,:,V_s_l:V_e_l,H_s_l:H_e_l]
                    full_depth_map[:,:,V_s:V_e,H_s:H_e] = depth_map.clone()[0,:,:,V_s_l:V_e_l,H_s_l:H_e_l]
                    full_depth_mask[:,:,V_s:V_e,H_s:H_e] = depth_mask.clone()[0,:,:,V_s_l:V_e_l,H_s_l:H_e_l]

            # --- Final Image Assembly ---
            # Stitch all the patches together to form the final full-resolution outputs.
            col_est = local2global_color(args, num_patches, full_patches)
            col_shpd = local2global_color(args, num_patches, full_patches_shpd, pair=False)
            col_refoc = local2global_color(args, num_patches, full_patches_refoc, pair=False)
            bndry_est = local2global_bndry(args, num_patches, full_local_boundaries)
            global_depth_map, confidence_map = local2global_depth(args, H_patches, W_patches, num_patches, full_depth_map, full_depth_mask)
            
            # Filter the depth map based on confidence. Pixels with low confidence are set to zero.
            depth_map = np.where(confidence_map > 0.05, global_depth_map, np.zeros_like(global_depth_map))

            running_time = time.time() - start_time
            total_running_time += running_time

            # --- Evaluation ---
            # Evaluate the final depth map against the ground truth.
            error_mask = depth_map>0.0
            delta1, delta2, delta3, RMSE, AbsRel = eval_depth(depth_map, gt_depth.detach().cpu().numpy(), error_mask, crop=args.crop)
            total_delta1 += delta1
            total_delta2 += delta2
            total_delta3 += delta3
            total_RMSE += RMSE
            total_AbsRel += AbsRel
            print(f'--- Error metrics: delta1 ={delta1: .3f}, delta2 ={delta2: .3f}, delta3 ={delta3: .3f}, RMSE ={RMSE: .3f} cm, AbsRel ={AbsRel: .3f} cm')

            result_plot = visualizer.visualize(img_ny.detach().cpu().numpy()[0,0,:,:,:],
                                               img_ny.detach().cpu().numpy()[0,1,:,:,:],
                                               col_est[0,0,:,:,:].transpose(1, 2, 0),
                                               col_est[0,1,:,:,:].transpose(1, 2, 0),
                                               col_shpd[0,:,:,:].transpose(1, 2, 0),
                                               col_refoc[0,:,:,:].transpose(1, 2, 0),
                                               confidence_map[0,:,:],
                                               bndry_est[0,0,:,:],
                                               gt_depth[0,:,:].detach().cpu().numpy(),
                                               depth_map[0,:,:])
            cv2.imwrite(f'{args.log_path}/visualizations_big/{j}.png', result_plot)

            print(f'--- Running time:{running_time: .3f} s')

        n_sample = len(datasetloader)
        print(f'\nAverage running time:{total_running_time/n_sample: .3f} s')
        print(f'Average metrics for whole dataset: delta1 ={total_delta1/n_sample: .3f}, delta2 ={total_delta2/n_sample: .3f}, delta3 ={total_delta3/n_sample: .3f}, RMSE ={total_RMSE/n_sample: .3f} cm, AbsRel ={total_AbsRel/n_sample: .3f} cm')

if __name__ == "__main__":
    args = get_args('eval', big=True)

    device = torch.device(args.cuda)

    dataset_test = TestDataset(device, data_path=args.data_path)
    test_loader = DataLoader(dataset_test, batch_size=args.batch_size, shuffle=False)

    local_module = LocalStage().to(device)
    local_module.load_state_dict(torch.load(f'{args.model_path}/pretrained_local_stage.pth')) # change the path to your local stage weights
    local_module.eval()
    
    global_module = GlobalStage(in_parameter_size=38, out_parameter_size=12, device=device).to(device)
    global_module.load_state_dict(torch.load(f'{args.model_path}/pretrained_global_stage.pth')) # change the path to your global stage weights
    global_module.eval()

    depthCal = DepthEtas(args, device)
    helper = PostProcess(args, depthCal, device)
    visualizer = Visualizer(args.rho_prime, img_size=args.big_img_size[0], scale=2)
    depth_estimator(args, local_module, global_module, helper, visualizer, test_loader)