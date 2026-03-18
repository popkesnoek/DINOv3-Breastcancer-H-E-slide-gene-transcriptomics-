import numpy as np
import os
import glob
import matplotlib.pyplot as plt

# Load your saved predictions


def plot_specific_patch(data, out_dir, prefix):

    patients = data["patient"]
    sections = data["section"]
    coords = data["coord"]
    true_counts = data["counts"]
    pred_counts = data["predictions"]
    gene_names = data["gene_names"]

    # Select target patch
    target_patient = "BC23903"
    target_section = "C1"
    target_coord = (19, 17)  # matches C1_19_17.jpg

    # Find index of this patch
    mask = [
        (p == target_patient) and 
        (s == target_section) and 
        (c[0] == target_coord[0]) and 
        (c[1] == target_coord[1])
        for p, s, c in zip(patients, sections, coords)
    ]

    indices = np.where(mask)[0]
    if len(indices) == 0:
        raise ValueError("Patch not found in predictions!")

    idx = indices[0]

    # Extract values for this patch
    true_patch = true_counts[idx]
    pred_patch = pred_counts[idx]



    plt.figure(figsize=(6,6))
    plt.scatter(true_patch, pred_patch, alpha=0.5)
    plt.xlabel("True Expression")
    plt.ylabel("Predicted Expression")
    plt.title(f"{prefix}|{target_patient} {target_section} {target_coord}")
    plt.plot([true_patch.min(), true_patch.max()],
            [true_patch.min(), true_patch.max()],
            color="red", linestyle="--")  # y=x line

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path1 = os.path.join(out_dir, f"{prefix}_patch_scatter_{target_patient}_{target_section}_{target_coord[0]}_{target_coord[1]}.png")
    plt.savefig(out_path1, dpi=200, bbox_inches="tight")
    plt.close()


    # Top-20 genes (by true expression)
    top_genes_idx = np.argsort(true_patch)[-20:][::-1]
    plt.figure(figsize=(10,6))
    plt.bar(range(20), true_patch[top_genes_idx], alpha=0.6, label="True")
    plt.bar(range(20), pred_patch[top_genes_idx], alpha=0.6, label="Predicted")
    plt.xticks(range(20), np.array(gene_names)[top_genes_idx], rotation=90)
    plt.ylabel("Expression")
    plt.legend()
    plt.title(f"{prefix}|{target_patient} {target_section} {target_coord}")
    plt.tight_layout()

    out_path2 = os.path.join(out_dir, f"{prefix}_patch_top20_{target_patient}_{target_section}_{target_coord[0]}_{target_coord[1]}.png")
    plt.savefig(out_path2, dpi=200, bbox_inches="tight")
    plt.close()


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

    base_dir = "/gpfs/home6/psnoek/base_line/"
    for model_name, npz_path in iter_model_npz(base_dir, pattern="epoch_best.npz"):
        print(f"\n=== {model_name} ===")
        print(f"Loading: {npz_path}")

        data = np.load(npz_path, allow_pickle=True)
        model_dir = os.path.dirname(npz_path)

        plot_specific_patch(data, out_dir=model_dir, prefix=model_name)
