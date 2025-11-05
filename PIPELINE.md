# Blurry-Edges Model: Information Flow and Pipeline

This document outlines the end-to-end information flow of the Blurry-Edges model, from input data to final depth map output. The primary pipeline is executed in the `depth_estimator` function within `blurry_edges_test.py` (for standard images) and `blurry_edges_test_big.py` (for large images).

The pipeline can be broken down into five main stages:

1.  **Data Loading & Pre-processing**
2.  **Local Stage: Initial Parameter Estimation**
3.  **Intermediate Color Estimation**
4.  **Global Stage: Parameter Refinement**
5.  **Final Reconstruction & Evaluation**

---

## High-Level Diagram

```
[Input Image Pair]
       |
       v
[1. Patch Extraction (nn.Unfold)] --> [Image Patches]
       |
       v
[2. LocalStage Model (CNN)] --> [10 Initial Parameters per patch]
       |
       v
[3. Intermediate Color Estimation (PostProcess.get_colors)] --> [Initial Colors]
       |
       v
[4. GlobalStage Model (Transformer)] --> [12 Refined Parameters per patch]
       |
       v
[5. Final Reconstruction (PostProcess.get_patches)] --> [Reconstructed Patches, Depth Maps, Boundaries]
       |
       v
[Stitching (nn.Fold)] --> [Full-Res Depth Map, Confidence Map, Reconstructed Images]
       |
       v
[Evaluation (eval_depth)] --> [Error Metrics]
```

---

## Detailed Step-by-Step Flow

The following trace details the function calls and data transformations through the `depth_estimator` function.

### 1. Data Loading & Pre-processing

-   **Module**: `data/dataset.py`
-   **Function**: `TestDataset.__getitem__`
-   **Description**: The `DataLoader` fetches a pair of differently focused input images (`img_ny`) and a ground truth depth map (`gt_depth`). The images are normalized by a brightness factor `alpha`.

### 2. Local Stage: Initial Parameter Estimation

-   **Module**: `blurry_edges_test.py` -> `depth_estimator`
-   **Function**: `torch.nn.Unfold`
-   **Description**: The input image pair is first decomposed into a sequence of small, overlapping patches (`img_patches`). This is a critical step that turns the image processing problem into a sequence processing problem.

-   **Module**: `models/local_stage.py`
-   **Function**: `LocalStage.forward`
-   **Description**: Each patch is fed into the `LocalStage` model, a ResNet-like CNN. The model processes the patch and outputs a vector of **10 initial parameters** that describe the blurry edge within that patch (geometric properties and blur coefficients).

### 3. Intermediate Color Estimation

-   **Module**: `utils/postprocessing_loss.py`
-   **Functions**: `PostProcess.forward` -> `PostProcess.get_patches` -> `PostProcess.get_colors`
-   **Description**: Before the global stage can refine the parameters, it needs more information. The initial parameters are used to estimate the foreground and background colors within each patch.
    1.  `params2dists`: The 8 geometric parameters are converted into signed distance fields, representing the distance of each pixel from the estimated V-shaped boundary.
    2.  `params2etas`: The 2 blur parameters are converted into `eta` values, which relate to the blur kernel size.
    3.  `dists2indicators`: The distance fields and `etas` are used to calculate occlusion indicators (`wedges`). These indicators represent the fractional contribution of the foreground and background to each pixel's color, modeling the blur.
    4.  `get_colors`: A linear least-squares problem (`Ax=y`) is solved for each patch, where `A` is the occlusion indicators, `y` is the original patch's pixel values, and `x` is the unknown foreground/background colors. This yields an initial color estimate for each patch.

### 4. Global Stage: Parameter Refinement

-   **Module**: `models/global_stage.py`
-   **Functions**: `GlobalStage.forward`
-   **Description**: The `GlobalStage` model, a Transformer, takes a sequence as input. This sequence is formed by concatenating the **initial 10 parameters** and the **estimated colors** for every patch in the image.
    1.  `PositionalEncoding`: A 2D positional encoding is added to the input sequence. This is crucial as it informs the Transformer of the spatial relationship between the patches, which it would otherwise not be aware of.
    2.  `TransformerEncoder`: The sequence is processed through multiple self-attention layers. This allows information to be shared across all patches, enabling the model to enforce global consistency and refine the parameters based on the context of the entire image.
    3.  The model outputs a vector of **12 refined parameters** for each patch. The two extra parameters allow for a more complex blur model (e.g., two different blur values for the two sides of the edge).

### 5. Final Reconstruction & Evaluation

-   **Module**: `utils/postprocessing_loss.py`
-   **Functions**: `PostProcess.forward` -> `PostProcess.get_patches` -> `local2global_*`
-   **Description**: The **12 refined parameters** are now used to generate the final, high-quality outputs.
    1.  `get_patches` is called again, but this time with `colors_only=False`. It uses the refined parameters to reconstruct:
        -   **Final Patches**: Re-rendered patches using the refined colors and geometry.
        -   **Sharpened/Refocused Patches**: Visualizations created by rendering the patches with different blur settings.
        -   **Local Boundaries**: A map of the edge location within each patch.
        -   **Local Depth Map**: A depth map for each patch, calculated by converting the refined `eta` parameters to depth values using `DepthEtas.etas2depth`.
    2.  `local2global_*` functions (`local2global_color`, `local2global_bndry`, `local2global_depth`): These functions use `torch.nn.Fold` to stitch the individual patch-based outputs (color, boundary, depth) back into full-resolution images. They correctly average the values in the overlapping regions to produce seamless results. This step also produces a `confidence_map`, which indicates how many patches contributed to each pixel's final depth value.

-   **Module**: `blurry_edges_test.py` -> `depth_estimator`
-   **Function**: `eval_depth` (from `utils/metrics.py`)
-   **Description**: The final, stitched `depth_map` is filtered using the `confidence_map`. This sparse but accurate depth map is then compared against the ground truth depth map (`gt_depth`) to calculate error metrics (delta1, RMSE, etc.).

-   **Module**: `utils/visualization.py`
-   **Function**: `Visualizer.visualize`
-   **Description**: The various outputs (reconstructed images, confidence map, boundary map, depth map) are compiled into a single visualization image and saved.
