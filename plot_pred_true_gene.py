import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import os 
import glob
import matplotlib.image as mpimg


def plot_truevspredicted(data, gene, out_dir, prefix, image_path):
    coords = data["coord"]
    sections = data["section"]        
    y_true = data["counts"]       
    y_pred = data["predictions"]  
    gene_names = data["gene_names"]
    
    # Note: Applying this to the X-axis stretches the width
    y_stretch = 1.1
    
    try:
        gene_idx = list(gene_names).index(gene)
    except ValueError:
        print(f"Gene {gene} not found in gene_names.")
        return

    true_gene = y_true[:, gene_idx]
    pred_gene = y_pred[:, gene_idx]
    
    # Standardize the data (Z-score calculation)
    true_mean, true_std = np.mean(true_gene), np.std(true_gene)
    pred_mean, pred_std = np.mean(pred_gene), np.std(pred_gene)
    
    true_gene_z = (true_gene - true_mean) / true_std if true_std > 0 else (true_gene - true_mean)
    pred_gene_z = (pred_gene - pred_mean) / pred_std if pred_std > 0 else (pred_gene - pred_mean)

    unique_sections = np.unique(sections)
    vmin, vmax = -2, 2
    dot_size = 40

    for sec in unique_sections:
        mask = np.array(sections) == sec
        
        sec_coords = coords[mask]
        sec_true = true_gene_z[mask]
        sec_pred = pred_gene_z[mask]

        # Create a 1x4 grid for the subplots
        fig, axs = plt.subplots(1, 4, figsize=(20, 5))

        # --- Subplot 1: Original Tissue Image ---
        try:
            img = mpimg.imread(image_path)
            image_loaded = True
            axs[0].imshow(img)
        except FileNotFoundError:
            print(f"Warning: Could not find image at {image_path}")
            image_loaded = False
            axs[0].text(0.5, 0.5, "Image not found", ha='center', va='center')
        
        axs[0].axis('off')
        axs[0].set_title("(a)", y=-0.1)

        # --- Subplot 2: True Expression ---
        sc1 = axs[1].scatter(sec_coords[:, 0] * y_stretch, sec_coords[:, 1],
                             c=sec_true, cmap="viridis", s=dot_size, vmin=vmin, vmax=vmax)
        axs[1].invert_yaxis()
        axs[1].set_aspect('equal', adjustable='datalim')
        axs[1].axis('off')
        axs[1].set_title("(b)", y=-0.1)

        # --- Subplot 3: Predicted Expression ---
        sc2 = axs[2].scatter(sec_coords[:, 0] * y_stretch, sec_coords[:, 1],
                             c=sec_pred, cmap="viridis", s=dot_size, vmin=vmin, vmax=vmax)
        axs[2].invert_yaxis()
        axs[2].set_aspect('equal', adjustable='datalim')
        axs[2].axis('off')
        axs[2].set_title("(c)", y=-0.1)

        # --- Subplot 4: Overlay ---
        if image_loaded:
            axs[3].imshow(img, zorder=1)
            
            # =======================================================
            # AUTOMATIC ALIGNMENT MATH
            # =======================================================
            img_h, img_w = img.shape[:2]
            
            # 1. Apply the stretch so the math measures the final shape
            stretched_x = sec_coords[:, 0] * 1.10
            raw_y = sec_coords[:, 1]
            
            # 2. Get the bounds of the coordinates
            min_x, max_x = stretched_x.min(), stretched_x.max()
            min_y, max_y = raw_y.min(), raw_y.max()
            coord_w = max_x - min_x
            coord_h = max_y - min_y
            
            # 3. Calculate scale factor to make the grid fit ~85% of the image
            # (Tweak 0.85 to 0.90 or 0.95 if the tissue goes right to the image edges)
            scale_factor = min(img_w / coord_w, img_h / coord_h) * 0.85
            
            # 4. Find the center points
            img_center_x, img_center_y = img_w / 2.0, img_h / 2.0
            coord_center_x = ((max_x + min_x) / 2.0) * scale_factor
            coord_center_y = ((max_y + min_y) / 2.0) * scale_factor
            
            # 5. Calculate perfect offsets
            x_offset = img_center_x - coord_center_x
            y_offset = img_center_y - coord_center_y

            manual_y_shift = -700  # <--- TWEAK THIS: Start with -80 to nudge it up
            manual_x_shift = -300

            print(f"Auto-Alignment -> Scale: {scale_factor:.2f} | X_offset: {x_offset:.2f} | Y_offset: {y_offset:.2f}")

            # Apply everything
            overlay_coords_x = (stretched_x * scale_factor) + x_offset + manual_x_shift
            overlay_coords_y = (raw_y * scale_factor) + y_offset + manual_y_shift

        else:
            # Fallback if image fails to load
            overlay_coords_x = sec_coords[:, 0] * y_stretch
            overlay_coords_y = sec_coords[:, 1]

        # Plot the overlay
        axs[3].scatter(overlay_coords_x, overlay_coords_y,
                       c=sec_pred, cmap="viridis", s=dot_size, 
                       vmin=-2, vmax=2, alpha=0.7, zorder=5)

        if not image_loaded:
            axs[3].set_aspect('equal', adjustable='datalim')
            axs[3].invert_yaxis()
            
        axs[3].axis('off')
        axs[3].set_title("(d) Overlay", y=-0.1, fontsize=14)

        # --- Shared Colorbar (Legend) ---
        cbar_ax = fig.add_axes([0.33, -0.05, 0.57, 0.04]) 
        cbar = fig.colorbar(sc2, cax=cbar_ax, orientation="horizontal")
        cbar.set_label("Standard deviations from mean", fontsize=10)
        cbar.set_ticks([-2, -1, 0, 1, 2])
        cbar.outline.set_visible(False)

        # Save and display
        out_path = os.path.join(out_dir, f"{prefix}_img_vs_true_vs_pred_{gene}_sec{sec}.png")
        plt.savefig(out_path, bbox_inches="tight", dpi=300)
        plt.show()

def PCC_calc(data,data_path):
    coords = data["coord"]
    sections = data["section"]
    y_true = data["counts"]        # (num_spots, num_genes)
    y_pred = data["predictions"]   # (num_spots, num_genes)
    gene_names = data["gene_names"]

    # ---- Compute PCC per gene ----
    n_genes = y_true.shape[1]
    pccs = []

    for g in range(n_genes):
        true_vals = y_true[:, g]
        pred_vals = y_pred[:, g]

        if np.std(true_vals) == 0 or np.std(pred_vals) == 0:
            pccs.append(np.nan)
        else:
            r, _ = pearsonr(true_vals, pred_vals)
            pccs.append(r)

    pccs = np.array(pccs)
    # ---- Rank top 10 genes ----
    top_idx = np.argsort(-np.abs(pccs))[:10]
    top_genes = gene_names[top_idx]
    top_scores = pccs[top_idx]

    print("Top 10 genes by Pearson correlation coefficient:")
    for g, r in zip(top_genes, top_scores):
        print(f"{g}: {r:.4f}")

    print("datapath", data_path)
    print("model_name", model_name)
    print("model directory", model_dir)
    os.makedirs(data_path, exist_ok=True)
    out_path = os.path.join(data_path, "epoch_best_PCC.npz")

    np.savez(
        out_path,
        coord=coords,
        section=sections,
        counts=y_true,
        predictions=y_pred,
        gene_names=gene_names,
        pccs=pccs  # new field
        ) 
 
def PCC_gene(data,gene):
    gene_names = data["gene_names"]
    pccs = data["pccs"]
    try:
        idx = np.where(gene_names == gene)[0][0]
        return pccs[idx]
    except IndexError:
        return None


def iter_model_npz(base_dir, pattern="epoch_best.npz"):
    """
    Yields (model_name, npz_path) for each model directory that contains matching npz files.
    """
    # model dirs: base_dir/alexnet, base_dir/vgg16, ...
    for model_name in sorted(os.listdir(base_dir)):
        model_dir = os.path.join(base_dir, model_name)
        if not os.path.isdir(model_dir):
            continue

        # find npz files inside the model dir
        matches = sorted(glob.glob(os.path.join(model_dir, pattern)))
        for npz_path in matches:
            yield model_name, npz_path



if __name__=='__main__':

    # Load saved predictions
    base_dir = "/gpfs/home6/psnoek/base_line/"
    gene='ACTB'  # pick your gene of interest

    # The path to your tissue image
    slide_image_path = "/gpfs/home6/psnoek/data/HER2_non_luminal/BC23903/BC23903_C2.jpg"

    for model_name, npz_path in iter_model_npz(base_dir, pattern="epoch_best.npz"):
        print(f"\n=== {model_name} ===")
        print(f"Loading: {npz_path}")

        data = np.load(npz_path, allow_pickle=True)

        # If PCC_calc writes outputs, pass the model folder as output path
        model_dir = os.path.dirname(npz_path)
        PCC_calc(data, model_dir)


        plot_truevspredicted(data, gene, out_dir=model_dir, prefix=model_name, image_path=slide_image_path)
        pcc_path = os.path.join(model_dir, "epoch_best_PCC.npz")
        data_pcc = np.load(pcc_path, allow_pickle=True)
        pcc_value = PCC_gene(data_pcc, gene)

        if pcc_value is not None:
            print(f"PCC for {gene}: {pcc_value:.4f}")
        else:
            print(f"Gene {gene} not found in gene_names.")
