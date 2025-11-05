"""
This script defines the command-line arguments for various scripts in the project
using Python's `argparse` module. It centralizes the configuration for training,
data generation, and evaluation, allowing for easy modification of hyperparameters.
"""
import argparse

def get_args(mode, big=False):
    """
    Configures and parses command-line arguments based on the script's mode.

    Args:
        mode (str): The mode of operation. This determines which set of arguments
                    is added to the parser. Examples: 'local_train', 'global_train',
                    'data_gen_train_val', 'eval'.
        big (bool): A flag used in 'eval' mode to specify whether to use settings
                    for large images.

    Returns:
        argparse.Namespace: An object containing the parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Arguments for Blurry-Edges project")

    # ===================================
    # ===== Basic/Shared Settings =====
    # ===================================
    parser.add_argument('--cuda', type=str, default='cuda:0', help='Specify the CUDA device to use (e.g., "cuda:0").')
    parser.add_argument('--model_path', type=str, default='./pretrained_weights', help='Path to save/load model weights.')
    parser.add_argument('--img_size', type=int, nargs=2, default=[147,147], help='Size of the image blocks for processing [H, W].')
    parser.add_argument('--big_img_size', type=int, nargs=2, default=[587,587], help='Size of the full large-resolution images [H, W].')
    parser.add_argument('--R', type=int, default=21, help='The size of the square patches (R x R) extracted from images.')
    parser.add_argument('--w', type=float, default=1, help='A geometric parameter for the wedge model in the loss function.')
    parser.add_argument('--alpha_lambda', type=float, default=5e-3, help='Coefficient for calculating the ridge regression regularization term.')
    parser.add_argument('--cam_params', type=dict, default={'s': 0.1104, 'rho_1': 10.0, 'rho_2': 10.2, 'sigma_cam': 0.003, 'pixel_pitch': 5.86e-6}, help='A dictionary of intrinsic camera parameters.')
    parser.add_argument('--mag', type=float, default=4, help='Magnification factor of the optical system.')

    # ========================================
    # ===== Synthetic Data Generation =====
    # ========================================
    if mode == 'data_gen_train_val':
        parser.add_argument('--data_path', type=str, default='./data/data_train_val', help='Path to save the generated training/validation dataset.')
        parser.add_argument('--num_sample_train', type=int, default=8000, help='Number of samples to generate for the training set.')
        parser.add_argument('--num_sample_val', type=int, default=2000, help='Number of samples to generate for the validation set.')
        parser.add_argument('--num_shape', type=int, nargs=2, default=[15,26], help='Range for the number of random shapes to generate in each image.')
        parser.add_argument('--Z_range', type=float, nargs=2, default=[0.75,1.18], help='Range of distances (depth) of objects from the camera, in meters.')
        parser.add_argument('--alpha', type=float, nargs=2, default=[180.0,200.0], help='Range for the maximum average number of photons (brightness/exposure).')
        parser.add_argument('--sigma', type=float, default=2, help='Read noise coefficient for simulating sensor noise.')

    # =================================
    # ===== Local Stage Training =====
    # =================================
    elif mode == 'local_train':
        parser.add_argument('--data_path', type=str, default='./data/data_train_val/patches', help='Path to the dataset of patches.')
        parser.add_argument('--log_path', type=str, default='./logs', help='Path to save training logs.')
        parser.add_argument('--epoch_num', type=int, default=1000, help='Total number of training epochs.')
        parser.add_argument('--learning_rate', type=float, default=6e-5, help='Initial learning rate.')
        parser.add_argument('--batch_size', type=int, default=64, help='Number of samples per batch.')
        # Beta weights for the local loss components
        parser.add_argument('--beta_bndry_loc', type=float, default=0.001, help='Weight for the boundary localization loss.')
        parser.add_argument('--beta_smthns', type=float, default=0.0005, help='Weight for the smoothness loss.')
        parser.add_argument('--dynamic_epoch', type=int, default=200, help='The number of epochs over which to anneal the beta weights (curriculum learning).')
    
    # =================================================
    # ===== Global Stage Data Pre-calculation =====
    # =================================================
    elif mode == 'global_pre':
        parser.add_argument('--stride', type=int, default=2, help='Stride for patch extraction.')
        parser.add_argument('--data_path', type=str, default='./data/data_train_val', help='Path to the full image dataset.')
        parser.add_argument('--batch_size', type=int, default=1, help='Batch size for pre-calculation.')
    
    # ==================================
    # ===== Global Stage Training =====
    # ==================================
    elif mode == 'global_train':
        parser.add_argument('--stride', type=int, default=2, help='Stride for patch extraction.')
        parser.add_argument('--data_path', type=str, default='./data/data_train_val', help='Path to the dataset for the global stage.')
        parser.add_argument('--log_path', type=str, default='./logs', help='Path to save training logs.')
        parser.add_argument('--epoch_num', type=int, default=350, help='Total number of training epochs.')
        parser.add_argument('--learning_rate', type=float, default=1e-4, help='Initial learning rate.')
        parser.add_argument('--batch_size', type=int, default=8, help='Number of samples per batch.')

        # Gamma weights for the complex global loss function. These are defined as ranges for curriculum learning.
        # Format: [start_phase1, end_phase1/start_phase2, end_phase2]
        parser.add_argument('--gamma_color', type=float, nargs=3, default=[1.0,0.1,0.1], help='Weight for the color reconstruction error.')
        parser.add_argument('--gamma_color_cons', type=float, nargs=3, default=[0.2,0.1,0.05], help='Weight for the color consistency error.')
        parser.add_argument('--gamma_bndry_cons', type=float, nargs=3, default=[0.05,0.05,0.02], help='Weight for the boundary consistency error.')
        parser.add_argument('--gamma_smthns', type=float, nargs=3, default=[0.005,0.1,0.002], help='Weight for the smoothness error.')
        parser.add_argument('--gamma_smthns_cons', type=float, nargs=3, default=[0.005,0.1,0.002], help='Weight for the smoothness consistency error.')
        parser.add_argument('--gamma_bndry_loc', type=float, nargs=3, default=[0.0001,0.05,0.0001], help='Weight for the boundary localization error.')
        parser.add_argument('--gamma_depth', type=float, nargs=3, default=[0.0001,0.05,0.5], help='Weight for the depth error.')

        # Key epochs that define the phases of the curriculum learning schedule.
        parser.add_argument('--dynamic_epoch', type=int, nargs=3, default=[30,100,200], help='Key epochs for the dynamic gamma scheduling.')
        
        # Transformer model parameters
        parser.add_argument('--input_size', type=int, default=38, help='Input feature dimension for the global stage transformer.')
        parser.add_argument('--output_size', type=int, default=12, help='Output feature dimension for the global stage transformer.')

    # ========================================
    # ===== Realistic Data Generation =====
    # ========================================
    if mode == 'data_gen_test':
        parser.add_argument('--data_path', type=str, default='./data/data_test', help='Path to save the generated test dataset.')
        parser.add_argument('--frgd_path', type=str, default='./data/MS_COCO_annotations/', help='Path to foreground images (e.g., MS COCO).')
        parser.add_argument('--bkgd_path', type=str, default='./data/Painting/', help='Path to background images (e.g., paintings).')
        parser.add_argument('--num_sample_test', type=int, default=200, help='Number of samples to generate for the testing set.')
        parser.add_argument('--Z_range', type=float, nargs=2, default=[0.75,1.18], help='Range of depths for objects, in meters.')
        parser.add_argument('--alpha', type=int, nargs=2, default=[180,200], help='Range for the maximum average number of photons.')
        parser.add_argument('--sigma', type=float, default=2, help='Read noise coefficient.')

    # ============================
    # ===== Evaluation =====
    # ============================
    elif mode == 'eval':
        parser.add_argument('--stride', type=int, default=2, help='Stride for patch extraction.')
        parser.add_argument('--log_path', type=str, default='./logs', help='Path to save evaluation results and visualizations.')
        parser.add_argument('--batch_size', type=int, default=1, help='Batch size for evaluation (usually 1).')
        parser.add_argument('--crop', type=int, default=10, help='Amount to crop from image borders before evaluation to remove boundary artifacts.')
        parser.add_argument('--rho_prime', type=float, default=10.39, help='Equivalent optical power for simulating digital refocusing.')
        parser.add_argument('--densify', type=str, default=None, help='Optional depth map densification method.', choices=[None, 'pp', 'w'])
        if big:
            # Specific settings for evaluating large images
            parser.add_argument('--n_margin_patch', type=int, default=10, help='Number of margin patches to discard from each block to avoid stitching artifacts.')
            parser.add_argument('--data_path', type=str, default='./data/data_test_big', help='Path to the large-resolution test dataset.')
        else:
            parser.add_argument('--data_path', type=str, default='./data/data_test', help='Path to the standard test dataset.')

    return parser.parse_args()
