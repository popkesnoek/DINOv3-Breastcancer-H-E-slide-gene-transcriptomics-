
import torch
torch.multiprocessing.set_sharing_strategy("file_system")
import random
import argparse
import math
import torchvision
import pathlib
import numpy as np
import os
from sklearn import metrics
import pandas
import pickle
import collections
import time
import PIL
import copy
from copy import deepcopy
# import ensembl ## local file created from Identity Disct class below
#### metric.py
### R2, RMSE, RMAE, CC
import glob
import collections
import numpy as np
import mygene
import torchvision
import torch
import torch.nn.functional as F
import efficientnet_pytorch
import timm
from timm.models.vision_transformer import VisionTransformer
import torch.nn as nn
import pandas as pd

base_dir='/gpfs/home6/psnoek/'

def average_correlation_coefficient(y_pred, y_true):
    """
    Calculate Average Correlation Coefficient
    Args:
        y_true (array-like): np.ndarray or torch.Tensor of dimension N x d with actual values
        y_pred (array-like): np.ndarray or torch.Tensor of dimension N x d with predicted values
    Returns:
        float: Average Correlation Coefficient 
    Raises: 
        ValueError: If Parameters are not both of type np.ndarray or torch.Tensor 
    """
    if isinstance(y_true, np.ndarray) and isinstance(y_pred, np.ndarray):
        top = np.sum((y_true - np.mean(y_true, axis=0)) *
                     (y_pred - np.mean(y_pred, axis=0)), axis=0)
        bottom = np.sqrt(np.sum((y_true - np.mean(y_true, axis=0))**2, axis=0) *
                         np.sum((y_pred - np.mean(y_pred, axis=0))**2, axis=0))
        return np.sum(top / bottom) / len(y_true[0])

    elif isinstance(y_true, torch.Tensor) and isinstance(y_pred, torch.Tensor):
        top = torch.sum((y_true - torch.mean(y_true, dim=0))
                        * (y_pred - torch.mean(y_pred, dim=0)), dim=0)
        bottom = torch.sqrt(torch.sum((y_true - torch.mean(y_true, dim=0))**2, dim=0) *
                            torch.sum((y_pred - torch.mean(y_pred, dim=0))**2, dim=0))
        return torch.sum(top / bottom) / len(y_true[0])

    else:
        raise ValueError('y_true and y_pred must be both of type numpy.ndarray or torch.Tensor')

### Training Loop ###
def fit(model, train_loader, optim, criterion, args, device, scaler=None, accum_steps=1):
    """
    Training loop for the model
    Args:
        model: The model to be trained
        train_loader: DataLoader for the training data
        optim: The optimizer for updating model parameters
        criterion: The loss function
        args: Additional arguments
        device: Device on which to perform the training
    Returns:
        Tuple: (total_loss, total_aMAE, total_aRMSE, total_aCC) or (total_main_loss, main_aMAE, main_aRMSE, main_aCC)
    """
    print('-' * 10)
    print('Training:')
    model.train()
    total_loss = 0
    total_main_loss = 0
    total_aux_loss = 0

    epoch_count = []
    epoch_preds = []
    aux_count = []
    aux_preds = []

    if args.aux_ratio != 0:  # Return auxiliary, revise model and loss
        for (i, (X, y, aux, c, ind, pat, s, pix)) in enumerate(train_loader):
            X, y, aux = X.to(device), y.to(device), aux.to(device)
            pred = model(X)

            epoch_count.append(y.cpu().detach().numpy())
            epoch_preds.append(pred[0].cpu().detach().numpy())
            aux_count.append(aux.cpu().detach().numpy())
            aux_preds.append(pred[1].cpu().detach().numpy())

            optim.zero_grad()

            main_loss = criterion(pred[0], y)
            aux_loss = criterion(pred[1], aux)
            loss = main_loss + args.aux_weight * aux_loss
            total_loss += loss.cpu().detach().numpy()
            total_main_loss += main_loss.cpu().detach().numpy()
            total_aux_loss += aux_loss.cpu().detach().numpy()

            if args.debug and i == 3:
                break

            loss.backward()
            optim.step()

        total_loss /= len(train_loader)
        total_main_loss /= len(train_loader)
        total_aux_loss /= len(train_loader)

        epoch_count = np.concatenate(epoch_count)
        epoch_preds = np.concatenate(epoch_preds)
        aux_count = np.concatenate(aux_count)
        aux_preds = np.concatenate(aux_preds)

        main_aMAE = metrics.mean_absolute_error(epoch_count, epoch_preds)
        main_aRMSE = np.sqrt(metrics.mean_squared_error(epoch_count, epoch_preds))
        main_aCC = average_correlation_coefficient(epoch_preds, epoch_count)

        aux_aMAE = metrics.mean_absolute_error(aux_count, aux_preds)
        aux_aRMSE = np.sqrt(metrics.mean_squared_error(aux_count, aux_preds))
        aux_aCC = average_correlation_coefficient(aux_preds, aux_count)

        print("Total: Loss = {:.4f};".format(total_loss))
        print("Main : Loss = {:.4f}, aMAE = {:.4f}, aRMSE = {:.4f}, aCC = {:.4f};".format(
            total_main_loss, main_aMAE, main_aRMSE, main_aCC))
        print("Aux  : Loss = {:.4f}, aMAE = {:.4f}, aRMSE = {:.4f}, aCC = {:.4f};".format(
            total_aux_loss, aux_aMAE, aux_aRMSE, aux_aCC))

        return total_main_loss, main_aMAE, main_aRMSE, main_aCC

    else:
        for (i, (X, y, c, ind, pat, s, pix)) in enumerate(train_loader):
            X, y = X.to(device), y.to(device)
            pred = model(X)

            epoch_count.append(y.cpu().detach().numpy())
            epoch_preds.append(pred.cpu().detach().numpy())

            optim.zero_grad()

            loss = criterion(pred, y)

            total_loss += loss.cpu().detach().numpy()

            if args.debug and i == 3:
                break

            loss.backward()
            optim.step()

        total_loss /= len(train_loader)
        epoch_count = np.concatenate(epoch_count)
        epoch_preds = np.concatenate(epoch_preds)

        total_aMAE = metrics.mean_absolute_error(epoch_count, epoch_preds)
        total_aRMSE = np.sqrt(metrics.mean_squared_error(epoch_count, epoch_preds))
        total_aCC = average_correlation_coefficient(epoch_preds, epoch_count)

        print("Loss = {:.4f}, aMAE = {:.4f}, aRMSE = {:.4f}, aCC = {:.4f}".format(
            total_loss, total_aMAE, total_aRMSE, total_aCC))

        return total_loss, total_aMAE, total_aRMSE, total_aCC


def validate(model, val_loader, criterion, args, device):
    """
    Validation loop for the model
    Args:
        model: The model to be validated
        val_loader: DataLoader for the validation data
        criterion: The loss function
        args: Additional arguments
        device: Device on which to perform the validation
    Returns:
        Tuple: (total_loss, total_aMAE, total_aRMSE, total_aCC) or (total_main_loss, main_aMAE, main_aRMSE, main_aCC)
    """
    print('Validate:')
    model.eval()
    total_loss = 0
    total_main_loss = 0
    total_aux_loss = 0
    epoch_count = []
    epoch_preds = []
    aux_count = []
    aux_preds = []

    with torch.no_grad():
        if args.aux_ratio != 0:  # Return auxiliary, revise model and loss
            for (i, (X, y, aux, c, ind, pat, s, pix)) in enumerate(val_loader):
                X, y, aux = X.to(device), y.to(device), aux.to(device)
                pred = model(X)

                epoch_count.append(y.cpu().detach().numpy())
                epoch_preds.append(pred[0].cpu().detach().numpy())
                aux_count.append(aux.cpu().detach().numpy())
                aux_preds.append(pred[1].cpu().detach().numpy())

                main_loss = criterion(pred[0], y)  # batch-gene average
                aux_loss = criterion(pred[1], aux)
                loss = main_loss + args.aux_weight * aux_loss
                total_loss += loss.cpu().detach().numpy()
                total_main_loss += main_loss.cpu().detach().numpy()
                total_aux_loss += aux_loss.cpu().detach().numpy()

                if args.debug and i == 3:
                    break

            total_loss /= len(val_loader)
            total_main_loss /= len(val_loader)
            total_aux_loss /= len(val_loader)

            epoch_count = np.concatenate(epoch_count)
            epoch_preds = np.concatenate(epoch_preds)
            aux_count = np.concatenate(aux_count)
            aux_preds = np.concatenate(aux_preds)

            main_aMAE = metrics.mean_absolute_error(epoch_count, epoch_preds)
            main_aRMSE = np.sqrt(metrics.mean_squared_error(epoch_count, epoch_preds))
            main_aCC = average_correlation_coefficient(epoch_preds, epoch_count)

            aux_aMAE = metrics.mean_absolute_error(aux_count, aux_preds)
            aux_aRMSE = np.sqrt(metrics.mean_squared_error(aux_count, aux_preds))
            aux_aCC = average_correlation_coefficient(aux_preds, aux_count)

            print("Total: Loss = {:.4f};".format(total_loss))
            print("Main : Loss = {:.4f}, aMAE = {:.4f}, aRMSE = {:.4f}, aCC = {:.4f};".format(
                total_main_loss, main_aMAE, main_aRMSE, main_aCC))
            print("Aux  : Loss = {:.4f}, aMAE = {:.4f}, aRMSE = {:.4f}, aCC = {:.4f};".format(
                total_aux_loss, aux_aMAE, aux_aRMSE, aux_aCC))

            return total_main_loss, main_aMAE, main_aRMSE, main_aCC
        else:
            for (i, (X, y, c, ind, pat, s, pix)) in enumerate(val_loader):
                X, y = X.to(device), y.to(device)
                pred = model(X)

                epoch_count.append(y.cpu().detach().numpy())
                epoch_preds.append(pred.cpu().detach().numpy())
                loss = criterion(pred, y)  # batch-gene average
                total_loss += loss.cpu().detach().numpy()

                if args.debug and i == 3:
                    break

            total_loss /= len(val_loader)
            epoch_count = np.concatenate(epoch_count)
            epoch_preds = np.concatenate(epoch_preds)

            total_aMAE = metrics.mean_absolute_error(epoch_count, epoch_preds)
            total_aRMSE = np.sqrt(metrics.mean_squared_error(epoch_count, epoch_preds))
            total_aCC = average_correlation_coefficient(epoch_preds, epoch_count)

            print("Loss = {:.4f}, aMAE = {:.4f}, aRMSE = {:.4f}, aCC = {:.4f}".format(
                total_loss, total_aMAE, total_aRMSE, total_aCC))

            return total_loss, total_aMAE, total_aRMSE, total_aCC


def test(model, test_loader, criterion, device, args, epoch):
    """
    Test loop for the model
    Args:
        model: The model to be tested
        test_loader: DataLoader for the test data
        criterion: The loss function
        device: Device on which to perform the testing
        args: Additional arguments
        epoch: Current epoch
    Returns:
        Tuple: (total_loss, total_aMAE, total_aRMSE, total_aCC) or (total_main_loss, main_aMAE, main_aRMSE, main_aCC)
    """
    print('Test:')
    model.eval()
    total_loss = 0
    total_main_loss = 0
    total_aux_loss = 0

    epoch_count = []
    epoch_preds = []
    aux_count = []
    aux_preds = []
    patient = []
    section = []
    coord = []
    pixel = []

    with torch.no_grad():
        if args.aux_ratio != 0:  # Return auxiliary, revise model and loss
            for (i, (X, y, aux, c, ind, pat, s, pix)) in enumerate(test_loader):
                X, y, aux = X.to(device), y.to(device), aux.to(device)
                pred = model(X)

                epoch_count.append(y.cpu().detach().numpy())
                epoch_preds.append(pred[0].cpu().detach().numpy())

                aux_count.append(aux.cpu().detach().numpy())
                aux_preds.append(pred[1].cpu().detach().numpy())

                main_loss = criterion(pred[0], y)  # batch-gene average
                aux_loss = criterion(pred[1], aux)
                loss = main_loss + args.aux_weight * aux_loss
                total_loss += loss.cpu().detach().numpy()
                total_main_loss += main_loss.cpu().detach().numpy()
                total_aux_loss += aux_loss.cpu().detach().numpy()

                if args.debug and i == 3:
                    break

                patient += pat
                section += s
                coord.append(c.detach().numpy())
                pixel.append(pix.detach().numpy())

            total_loss /= len(test_loader)
            total_main_loss /= len(test_loader)
            total_aux_loss /= len(test_loader)

            epoch_count = np.concatenate(epoch_count)
            epoch_preds = np.concatenate(epoch_preds)

            aux_count = np.concatenate(aux_count)
            aux_preds = np.concatenate(aux_preds)

            main_aMAE = metrics.mean_absolute_error(epoch_count, epoch_preds)
            main_aRMSE = np.sqrt(metrics.mean_squared_error(epoch_count, epoch_preds))
            main_aCC = average_correlation_coefficient(epoch_preds, epoch_count)

            aux_aMAE = metrics.mean_absolute_error(aux_count, aux_preds)
            aux_aRMSE = np.sqrt(metrics.mean_squared_error(aux_count, aux_preds))
            aux_aCC = average_correlation_coefficient(aux_preds, aux_count)

            print("Total: Loss = {:.4f};".format(total_loss))
            print("Main : Loss = {:.4f}, aMAE = {:.4f}, aRMSE = {:.4f}, aCC = {:.4f};".format(
                total_main_loss, main_aMAE, main_aRMSE, main_aCC))
            print("Aux  : Loss = {:.4f}, aMAE = {:.4f}, aRMSE = {:.4f}, aCC = {:.4f};".format(
                total_aux_loss, aux_aMAE, aux_aRMSE, aux_aCC))

            coord = np.concatenate(coord)
            pixel = np.concatenate(pixel)

            if args.pred_root:
                model_dir = os.path.join(args.pred_root, str(args.model))
                pathlib.Path(os.path.dirname(model_dir + '/')).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(model_dir + "/epoch_" + str(epoch),  # stopped epoch + 1 - patience
                                    task="gene",
                                    counts=epoch_count,
                                    predictions=epoch_preds,
                                    aux_counts=aux_count,
                                    aux_predictions=aux_preds,
                                    coord=coord,
                                    patient=patient,
                                    section=section,
                                    pixel=pixel,
                                    ensg_names=test_loader.dataset.ensg_keep,
                                    gene_names=test_loader.dataset.gene_keep,
                                    aux_ensg_names=test_loader.dataset.ensg_aux,
                                    aux_gene_names=test_loader.dataset.gene_aux,
                                    )

            return {
                    "test_total_loss": float(total_loss),
                    "test_main_loss": float(total_main_loss),
                    "test_main_mae": float(main_aMAE),
                    "test_main_rmse": float(main_aRMSE),
                    "test_main_cc": float(main_aCC),
                    "test_aux_loss": float(total_aux_loss),
                    "test_aux_mae": float(aux_aMAE),
                    "test_aux_rmse": float(aux_aRMSE),
                    "test_aux_cc": float(aux_aCC),
                }
        else:
            for (i, (X, y, c, ind, pat, s, pix)) in enumerate(test_loader):
                X, y = X.to(device), y.to(device)
                pred = model(X)

                epoch_count.append(y.cpu().detach().numpy())
                epoch_preds.append(pred.cpu().detach().numpy())

                loss = criterion(pred, y)  # batch-gene average
                total_loss += loss.cpu().detach().numpy()

                if args.debug and i == 3:
                    break

                patient += pat
                section += s
                coord.append(c.detach().numpy())
                pixel.append(pix.detach().numpy())

            total_loss /= len(test_loader)
            epoch_count = np.concatenate(epoch_count)
            epoch_preds = np.concatenate(epoch_preds)

            total_aMAE = metrics.mean_absolute_error(epoch_count, epoch_preds)
            total_aRMSE = np.sqrt(metrics.mean_squared_error(epoch_count, epoch_preds))
            total_aCC = average_correlation_coefficient(epoch_preds, epoch_count)

            print("Loss = {:.4f}, aMAE = {:.4f}, aRMSE = {:.4f}, aCC = {:.4f}".format(
                total_loss, total_aMAE, total_aRMSE, total_aCC))

            coord = np.concatenate(coord)
            pixel = np.concatenate(pixel)

            if args.pred_root:
                model_dir = os.path.join(args.pred_root, str(args.model))
                pathlib.Path(os.path.dirname(model_dir + '/')).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(model_dir + "/epoch_" + str(epoch),  # stopped epoch + 1 - patience
                                    task="gene",
                                    counts=epoch_count,
                                    predictions=epoch_preds,
                                    coord=coord,
                                    patient=patient,
                                    section=section,
                                    pixel=pixel,
                                    ensg_names=test_loader.dataset.ensg_keep,
                                    gene_names=test_loader.dataset.gene_keep,
                                    )

            return {
                "test_total_loss": float(total_loss),
                "test_main_loss": float(total_loss),
                "test_main_mae": float(total_aMAE),
                "test_main_rmse": float(total_aRMSE),
                "test_main_cc": float(total_aCC),
                "test_aux_loss": float("nan"),
                "test_aux_mae": float("nan"),
                "test_aux_rmse": float("nan"),
                "test_aux_cc": float("nan"),
            }


class IdentityDict(dict):
    """Dictionary that defaults to the identity function if a key has
    no corresponding value.
    """
    def __missing__(self, key):
        return key

# Root directory (same as before)
root = os.path.dirname(os.path.realpath("__file__"))

# Try loading cached pickle
try:
    with open(os.path.join(root, "ensembl.pkl"), "rb") as f:
        symbol = pickle.load(f)

except FileNotFoundError:
    symbol = IdentityDict()
    mg = mygene.MyGeneInfo()

    # Query all human protein-coding genes
    res = mg.query(q="*", 
                       scopes=None, 
                       fields="ensembl.gene,symbol,type_of_gene", 
                       species="human",
                       size=1000,      # page size
                       fetch_all=True)
    print(res)
    # Build mapping only for protein-coding genes
    for entry in res:
        if entry.get("type_of_gene") == "protein-coding":
            if "ensembl" in entry and "symbol" in entry:
                ens = entry["ensembl"]
                sym = entry.get("symbol")
            if ens and sym:
                if isinstance(ens, list):
                    for e in ens:
                        gene_id = e.get("gene")
                        if gene_id:
                            symbol[gene_id] = sym
                elif isinstance(ens, dict):
                    gene_id = ens.get("gene")
                    if gene_id:
                        symbol[gene_id] = sym

    # Save to pickle for reuse
    with open(os.path.join(root, "ensembl.pkl"), "wb") as f:
        pickle.dump(symbol, f)
    print('written file')

# # --- Example usage ---
# print(symbol["ENSG00000141510"])   # TP53
# print(symbol["ENSG99999999999"])   # returns itself if not found

class EnsemblWrapper:
    def __init__(self, mapping):
        self.symbol = mapping

# Load the pickle
root = os.path.dirname(os.path.realpath(__file__))
with open(os.path.join(root, "ensembl.pkl"), "rb") as f:
    ensembl_dict = pickle.load(f)

# Wrap it so you can use ensembl.symbol
ensembl = EnsemblWrapper(ensembl_dict)

# Example usage
print(ensembl.symbol.get("ENSG00000141510"))  # TP53 or whatever is in your pickle

def get_mean_and_std(loader, args):
    t = time.time()
    mean = 0.
    std = 0.
    nb_samples = 0
    epoch_count = []

    for (i, (X, y, *_)) in enumerate(loader):
        if args.debug and i == 3:
            break

        batch_samples = X.size(0)
        X = X.view(batch_samples, X.size(1), -1)
        mean += X.mean(2).sum(0)
        std += X.std(2).sum(0)
        nb_samples += batch_samples
        epoch_count.append(y)

    mean /= nb_samples
    std /= nb_samples
    epoch_count = torch.cat(epoch_count, dim=0)
    mean_count = epoch_count.mean(0)
    std_count = epoch_count.std(0)

    # print("Computing mean and std of gene expressions, estimating mean ({:.4f}) and std ({:.4f}) took {:.4f}s".format(
    #     mean.item(), std.item(), time.time() - t))
    print("Computing mean and std of gene expressions, estimating mean {} and std {} took {:.4f}s".format(
    mean, std, time.time() - t))
    print()

    return mean.tolist(), std.tolist(), mean_count, std_count


class Generator(torch.utils.data.Dataset):  # for baseline
    def __init__(self,
                 patient=None,
                 test_mode=None,
                 window=224,
                 count_root=base_dir+'data/count_filtered/',
                 img_root=base_dir+'data/image_stained/',
                 count_cached=None,
                 img_cached=None,
                 transform=None,
                 ):
        self.dataset = sorted(glob.glob("{}*/*/*.npz".format(count_root)))

        if patient is not None:
            self.dataset = [d for d in self.dataset if ((d.split("/")[-2] in patient) or ((d.split("/")[-2], d.split("/")[-1].split("_")[0]) in patient))]

        self.test_mode = test_mode
        self.window = window

        self.count_root = count_root
        self.img_root = img_root

        self.count_cached = count_cached
        self.img_cached = img_cached

        self.transform = transform

        with open(self.count_root + "subtype.pkl", "rb") as f:
            self.subtype = pickle.load(f)

        self.slide = collections.defaultdict(dict)
        self.slide_mask = collections.defaultdict(dict)

        for (patient, section) in set([(d.split("/")[-2], d.split("/")[-1].split("_")[0]) for d in self.dataset]):
            self.slide[patient][section] = openslide.open_slide("{}{}/{}/{}_{}.jpg".format(self.img_root, self.subtype[patient], patient, patient, section))
            self.slide_mask[patient][section]  = openslide.open_slide("{}{}/{}/{}_{}_mask.jpg".format(self.img_root, self.subtype[patient], patient, patient, section))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        npz = np.load(self.dataset[index])
        count = npz["count"]
        pixel = npz["pixel"]
        patient = npz["patient"][0]
        section = npz["section"][0]
        coord = npz["index"]

        slide = self.slide[patient][section]
        slide_mask = self.slide_mask[patient][section]
        X = slide.read_region((pixel[0] - self.window  // 2, pixel[1] - self.window  // 2), 0, (self.window , self.window ))
        X = X.convert("RGB")
        X_mask = slide_mask.read_region((pixel[0] - self.window  // 2, pixel[1] - self.window  // 2), 0, (self.window , self.window ))
        X_mask = X_mask.convert("1")

        he = X
        he_mask = X_mask
        X = self.transform(X)
        X_mask = self.transform(X_mask)

        cached_count = "{}{}/{}/{}_{}_{}.npz".format(self.count_cached, self.subtype[patient], patient, section, coord[0], coord[1])
        cached_image = "{}{}/{}/{}/{}_{}_{}.jpg".format(self.img_cached, self.subtype[patient], patient, self.window, section, coord[0], coord[1])
        cached_image_mask = "{}{}/{}/{}/{}_{}_{}_mask.jpg".format(self.img_cached, self.subtype[patient], patient, self.window, section, coord[0], coord[1])

        pathlib.Path(cached_count.strip(cached_count.split('/')[-1])).mkdir(parents=True, exist_ok=True)
        pathlib.Path(cached_image.strip(cached_image.split('/')[-1])).mkdir(parents=True, exist_ok=True)

        if self.test_mode == None:
            white_ratio = torch.count_nonzero(X_mask * 255) / float(torch.numel(X_mask))

            if white_ratio < 0.5:
                shutil.copy(self.dataset[index], cached_count)
                he.save(cached_image)

        else:
            shutil.copy(self.dataset[index], cached_count)
            he.save(cached_image)

        return X, count


class SubGenerator(torch.utils.data.Dataset):  # for ablation
    def __init__(self,
                 patient=None,
                 window=224,
                 resolution=224,
                 count_root=base_dir+'data/count_filtered/',
                 img_root=base_dir+'data/image_stained/',
                 img_cached=None,
                 transform=None,
                 ):
        self.dataset = sorted(glob.glob("{}*/*/*.npz".format(count_root)))

        if patient is not None:
            self.dataset = [d for d in self.dataset if ((d.split("/")[-2] in patient) or ((d.split("/")[-2], d.split("/")[-1].split("_")[0]) in patient))]

        self.window = window
        self.resolution = resolution
        self.count_root = count_root
        self.img_root = img_root
        self.img_cached = img_cached
        self.transform = transform

        with open(self.count_root + "subtype.pkl", "rb") as f:
            self.subtype = pickle.load(f)

        self.slide = collections.defaultdict(dict)

        for (patient, section) in set([(d.split("/")[-2], d.split("/")[-1].split("_")[0]) for d in self.dataset]):
            self.slide[patient][section] = openslide.open_slide("{}{}/{}/{}_{}.jpg".format(self.img_root, self.subtype[patient], patient, patient, section))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        npz = np.load(self.dataset[index])
        count = npz["count"]
        pixel = npz["pixel"]
        patient = npz["patient"][0]
        section = npz["section"][0]
        coord = npz["index"]

        slide = self.slide[patient][section]
        X = slide.read_region((pixel[0] - self.window  // 2, pixel[1] - self.window  // 2), 0, (self.window , self.window ))
        X = X.convert("RGB")

        he = X

        if self.resolution != 224:
            he = torchvision.transforms.Resize((self.resolution, self.resolution))(he)
        cached_image = "{}{}/{}/{}/{}/{}_{}_{}.jpg".format(self.img_cached, self.subtype[patient], patient, self.window, self.resolution, section, coord[0], coord[1])
        pathlib.Path(cached_image.strip(cached_image.split('/')[-1])).mkdir(parents=True, exist_ok=True)

        he.save(cached_image)

        return X, count


class Spatial(torch.utils.data.Dataset):
    def __init__(self,
                 patient=None,
                 window=224,
                 resolution=224,
                 count_root=None,
                 img_root=None,
                 gene_filter=250,
                 aux_ratio=1,
                 transform=None,
                 normalization=None,
                 ):
        self.dataset = sorted(glob.glob("{}*/*/*.npz".format(count_root)))

        if patient is not None:
            self.dataset = [d for d in self.dataset if ((d.split("/")[-2] in patient) or ((d.split("/")[-2], d.split("/")[-1].split("_")[0]) in patient))]

        self.transform = transform
        self.window = window
        self.resolution = resolution
        self.count_root = count_root
        self.img_root = img_root
        self.gene_filter = gene_filter
        self.aux_ratio = aux_ratio
        self.normalization = normalization

        with open(base_dir+"data/count_filtered/subtype.pkl", "rb") as f:
            self.subtype = pickle.load(f)

        with open(base_dir+"data/count_filtered/gene.pkl", "rb") as f:
            self.ensg_names = pickle.load(f)

        self.mean_expression = np.load(base_dir+'data/count_filtered/mean_expression.npy')

        self.gene_names = list(map(lambda x: ensembl.symbol[x], self.ensg_names))
        # mg = mygene.MyGeneInfo()

        # # Query ensembl IDs
        # gene_info = mg.querymany(self.ensg_names, scopes='ensembl.gene', fields='symbol', species='human')

        # # Build dict ensembl → symbol
        # ensg2symbol = {g['query']: g.get('symbol', g['query']) for g in gene_info}

        # self.gene_names = [ensg2symbol[e] for e in self.ensg_names]

        keep_gene = set(list(zip(*sorted(zip(self.mean_expression, range(self.mean_expression.shape[0])))[::-1][:self.gene_filter]))[1])

        self.keep_bool = np.array([i in keep_gene for i in range(len(self.gene_names))])

        self.ensg_keep = [n for (n, f) in zip(self.ensg_names, self.keep_bool) if f]
        self.gene_keep = [n for (n, f) in zip(self.gene_names, self.keep_bool) if f]

        if self.aux_ratio != 0:
            self.aux_nums = int((len(self.gene_names) - self.gene_filter) * self.aux_ratio)
            aux_gene = set(list(zip(*sorted(zip(self.mean_expression, range(self.mean_expression.shape[0])))[::-1][self.gene_filter:self.gene_filter + self.aux_nums]))[1])
            self.aux_bool = np.array([i in aux_gene for i in range(len(self.gene_names))])
            self.ensg_aux = [n for (n, f) in zip(self.ensg_names, self.aux_bool) if f]
            self.gene_aux = [n for (n, f) in zip(self.gene_names, self.aux_bool) if f]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        npz = np.load(self.dataset[index])
        count = npz["count"]
        pixel = npz["pixel"]
        patient = npz["patient"][0]
        section = npz["section"][0]
        coord = npz["index"]
        # print(self.resolution)
        if self.resolution != 224:
            cached_image = "{}{}/{}/{}/{}/{}_{}_{}.jpg".format(self.img_root, self.subtype[patient], patient, self.window, self.resolution, section, coord[0], coord[1])
            # print(cached_image)
            X = PIL.Image.open(cached_image)
        else:
            cached_image = "{}{}/{}/{}/{}_{}_{}.jpg".format(self.img_root, self.subtype[patient], patient, self.window, section, coord[0], coord[1])
            # print('res224,cached_image')
            # print(self.resolution)
            X = PIL.Image.open(cached_image)

        if self.transform is not None:
            X = self.transform(X)

        if X.shape[1] != 224:
            X = torchvision.transforms.Resize((224, 224))(X)

        coord = torch.as_tensor(coord)
        index = torch.as_tensor([index])

        keep_count = count[self.keep_bool]
        y = torch.as_tensor(keep_count, dtype=torch.float)
        y = torch.log(1 + y)

        if self.normalization is not None:
            y = (y - self.normalization[0]) / self.normalization[1]

        if self.aux_ratio != 0:
            aux_count = count[self.aux_bool]
            aux = torch.as_tensor(aux_count, dtype=torch.float)
            aux = torch.log(1 + aux)

            return X, y, aux, coord, index, patient, section, pixel
        else:
            return X, y, coord, index, patient, section, pixel



def build_dino(model_name:str, pretrained: bool, img_size:int):
    """ Build DINO backbone and attach head """

    backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)

    feat_dim = getattr(backbone, "num_features", None)
    if feat_dim is None:
        backbone.eval()
        with torch.no_grad(): 
            dummy = torch.zeros(1, 3, img_size, img_size)
            out = backbone(dummy)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if out.ndim == 3:   # (B, T, D)
                feat_dim = out.shape[-1]
            else:              # (B, D)
                feat_dim = out.shape[1]

    return backbone, feat_dim


def get_base_model(model):
    """Handle DataParallel safely"""
    return model.module if hasattr(model, "module") else model


def freeze_all(model):
    m = get_base_model(model)
    for p in m.parameters():
        p.requires_grad = False


def unfreeze_head(model):
    m = get_base_model(model)
    for p in m.head.parameters():
        p.requires_grad = True


def unfreeze_last_n_blocks(model, n_blocks):
    """
    Unfreeze last n transformer blocks (ViT/DINO style)
    """
    m = get_base_model(model)

    if not hasattr(m.backbone, "blocks"):
        print("WARNING: backbone has no blocks attribute")
        return

    blocks = m.backbone.blocks
    n_blocks = min(n_blocks, len(blocks))

    for blk in blocks[-n_blocks:]:
        for p in blk.parameters():
            p.requires_grad = True


def unfreeze_norm_layers(model):
    """
    Keep LayerNorm / BatchNorm trainable (recommended)
    """
    m = get_base_model(model)
    for module in m.modules():
        if isinstance(module, (nn.LayerNorm, nn.BatchNorm2d, nn.GroupNorm)):
            for p in module.parameters():
                p.requires_grad = True


    
def apply_fine_tuning_schedule(model, epoch):
    """
    Schedule:
      - epochs 0-4: head only
      - epochs 5-11: head + last 1 block
      - epochs 12+: head + last 2 blocks
    """
    freeze_all(model)
    unfreeze_head(model)
    unfreeze_norm_layers(model)

    if epoch >= 5:
        unfreeze_last_n_blocks(model, n_blocks=1)
    elif epoch >= 12:
        unfreeze_last_n_blocks(model, n_blocks=2)

    m = get_base_model(model)
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    total = sum(p.numel() for p in m.parameters())
    print(f"[Finetune] Epoch {epoch}: trainable params = {trainable:,} / {total:,}")





def create_optimizer(model, lr_head = 1e-3, lr_backbone=1e-5, weight_decay = 1e-4):
    """
    Two groups:
      - head params: lr_head
      - unfrozen backbone params: lr_backbone
    """
    m = model.module if hasattr(model, "module") else model

    head_params = []
    backbone_params = []

    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("head."):
            head_params.append(p)
        else: 
            backbone_params.append(p)
    
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay})
    if head_params: 
        param_groups.append({"params": head_params, "lr": lr_head, "weight_decay": weight_decay})
    if not param_groups:
        raise RuntimeError("No trainable parameters found for optimizer")

    optimizer = torch.optim.AdamW(param_groups)
    return optimizer


class DinoWithAux(nn.Module):
    def __init__(self, backbone, feat_dim, out_dim, aux_dim):
        super().__init__()
        self.backbone = backbone
        self.head = AuxNet(feat_dim, out_dim, aux_dim)
    
    def forward(self, x):
        feats = self.backbone(x)
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
            print("DEBUG feats shape:", feats.shape)
        if feats.ndim ==3: 
            feats = feats[:, 0]
        return self.head(feats)


class AuxNet(torch.nn.Module):
    def __init__(self, input_dim, output, aux_output):
        super(AuxNet, self).__init__()
        self.fc = torch.nn.Linear(input_dim, output)
        self.aux_fc = torch.nn.Linear(input_dim, aux_output)

    def forward(self, x):
        y = self.fc(x)
        aux = self.aux_fc(x)
        return y, aux


def set_out_features(model, outputs):

    if hasattr(model, "head"):
        inputs = getattr(model, "num_features", None) or getattr(model, "embed_dim", None)

        if inputs is None and hasattr(model.head, "in_features"):
            inputs = model.head.in_features
        
        if inputs is None:
            if device is None:
                raise ValueError("device must be proveided")
            inputs = infer_backbone_feat_dim(model, device=device, img_size=img_size)
        
        model.head = torch.nn.Linear(int(inputs), outputs, bias=True)
        return model


def set_models(name, pretrained):
    if name == "dinov3_small_FT":
        return timm.create_model("vit_small_plus_patch16_dinov3_qkvb", pretrained=pretrained, num_classes=0)


    elif name == "dinov3_large_FT":
        return timm.create_model("vit_large_patch16_dinov3_qkvb", pretrained=pretrained, num_classes=0)

    elif name == 'dinov3_base_FT':
        model= timm.create_model('vit_base_patch16_dinov3_qkvb', pretrained=pretrained, num_classes=0)


def setup(train_patients, test_patients, args, device, cv=False):
    train_dataset = Spatial(train_patients,
                            count_root=base_dir+'training/counts/',
                            img_root=base_dir+'training/images/',
                            window=args.window,
                            resolution=args.resolution,
                            gene_filter=args.gene_filter,
                            aux_ratio=args.aux_ratio,
                            transform=torchvision.transforms.ToTensor())

    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=args.batch,
                                               num_workers=args.workers,
                                               shuffle=True)

    mean, std, count_mean, count_std = get_mean_and_std(train_loader, args)

    train_transform = torchvision.transforms.Compose([
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.RandomVerticalFlip(),
        torchvision.transforms.RandomApply([torchvision.transforms.RandomRotation((90, 90))]),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=mean, std=std)])

    train_dataset = Spatial(train_patients,
                            count_root=base_dir+'training/counts/',
                            img_root=base_dir+'training/images/',
                            window=args.window,
                            resolution=args.resolution,
                            gene_filter=args.gene_filter,
                            aux_ratio=args.aux_ratio,
                            transform=train_transform,
                            normalization=[count_mean, count_std])

    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=args.batch,
                                               num_workers=args.workers,
                                               shuffle=True)

    val_transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=mean, std=std)])

    if cv:
        test_dataset = Spatial(test_patients,
                               count_root=base_dir+'training/counts/',
                               img_root=base_dir+'training/images/',
                               window=args.window,
                               resolution=args.resolution,
                               gene_filter=args.gene_filter,
                               aux_ratio=args.aux_ratio,
                               transform=val_transform,
                               normalization=[count_mean, count_std])
    else:
        test_dataset = Spatial(test_patients,
                               count_root=base_dir+'test/counts/',
                               img_root=base_dir+'test/images/',
                               window=args.window,
                               resolution=args.resolution,
                               gene_filter=args.gene_filter,
                               aux_ratio=args.aux_ratio,
                               transform=val_transform,
                               normalization=[count_mean, count_std])

    test_loader = torch.utils.data.DataLoader(test_dataset,
                                              batch_size=args.batch,
                                              num_workers=args.workers,
                                              shuffle=True)


    criterion = torch.nn.MSELoss()

    if args.model.startswith('dinov3') and args.aux_ratio != 0:
        # choose timm model id
        if args.model == "dinov3_small_FT":
            timm_name = "vit_small_plus_patch16_dinov3_qkvb"
        elif args.model == "dinov3_large_FT":
            timm_name = "vit_large_patch16_dinov3_qkvb"
        elif args.model == "dinov3_base_FT":
            timm_name = "vit_base_patch16_dinov3_qkvb"
        else:
            raise ValueError(f"Unknown DINO model: {args.model}")


        backbone, feat_dim = build_dino(timm_name, pretrained=args.pretrained, img_size=args.window)
        model = DinoWithAux(backbone, feat_dim, train_dataset.gene_filter, train_dataset.aux_nums)
        model = model.to(device)
    
        if torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)

        m = model.module if hasattr(model, "module") else model
        print("Trainable params:", sum(p.numel() for p in m.parameters() if p.requires_grad))
        print("Head trainable:", sum(p.numel() for n,p in m.named_parameters() if p.requires_grad and n.startswith("head.")))
        print("Backbone trainable:", sum(p.numel() for n,p in m.named_parameters() if p.requires_grad and not n.startswith("head.")))

        optim = create_optimizer(model, 
            lr_head=args.learning_rate_head,
            lr_backbone=args.learning_rate_backbone,
            weight_decay=args.weight_decay,)

    else: 
        print("The model used is not a DINO model")
        architecture = set_models(args.model, args.pretrained)
        model = set_out_features(architecture, args.gene_filter).to(device)

        optim = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=5)

    return model, train_loader, test_loader, optim, lr_scheduler, criterion



def train_with_early_stopping(model, train_loader, val_loader, optim, criterion, device, args):
    print(model)
    early_stopping = EarlyStopping(patience=args.patience, min_delta=1e-4)
    lr_scheduler = LRScheduler(optim, patience=5)

    best_model_wts = copy.deepcopy(model.state_dict())  # keep best weights in memory
    best_val_loss = float("inf")
    best_epoch = 0

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    for epoch in range(args.epochs):
        print(f"\nEpoch #{epoch+1}")

        apply_fine_tuning_schedule(model, epoch)

        # ---- Training step ----
        train_loss, train_aMAE, train_aRMSE, train_aCC = fit(
            model, train_loader, optim, criterion, args, device, 
            scaler=scaler, 
            accum_steps=getattr(args, "accum_steps", 1)
        )

        # ---- Validation step ----
        val_loss, val_aMAE, val_aRMSE, val_aCC = validate(
            model, val_loader, criterion, args, device
        )

        # Report results
        print(f"Validation: Loss={val_loss:.4f}, MAE={val_aMAE:.4f}, RMSE={val_aRMSE:.4f}, CC={val_aCC:.4f}")

        # LR scheduling
        lr_scheduler(val_loss)

        # ---- Track best model ----
        if val_loss < best_val_loss - early_stopping.min_delta:
            best_val_loss = val_loss
            best_val_mae = val_aMAE
            best_val_rmse = val_aRMSE
            best_val_acc = val_aCC
            best_epoch = epoch + 1
            best_model_wts = copy.deepcopy(model.state_dict())
            print(f"INFO: New best model at epoch {best_epoch} (val_loss={val_loss:.4f})")

        # ---- Early stopping check ----
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"INFO: Early stopping at epoch {epoch+1}")
            break

        torch.cuda.empty_cache()

    # ---- Load best weights before returning ----
    print(f"Loading best model from epoch {best_epoch} with val_loss={best_val_loss:.4f}")
    model.load_state_dict(best_model_wts)

    
    # ---- Create model-specific folder ----
    model_dir = os.path.join(args.pred_root, str(args.model))
    os.makedirs(model_dir, exist_ok=True)

    # Save best model to disk as `.pkl`
    best_model_path = os.path.join(model_dir, "best_model.pkl")
    to_save = model.module if hasattr(model, "module") else model
    try: 
        torch.save(to_save, best_model_path)
        print("DEBUG: saved pkl to", best_model_path)
    except Exception as e:
        print("ERROR: torch.save failed:", repr(e))
        raise

    return model, best_epoch, best_val_loss, best_val_mae, best_val_rmse, best_val_acc


def get_spatial_patients():
    """
    Returns a dict of patients to sections.
    The keys of the dict are patient names (str), and the values are lists of
    section names (str). Calculated from the original images.
    """
    patient_section = map(lambda x: x.split("/")[-1].split(".")[0].split("_"), glob.glob(base_dir+"data/*/*/*_*.jpg"))
    patient = collections.defaultdict(list)
    for (p, s) in patient_section:
        patient[p].append(s)
    return patient


def patient_or_section(name):
    if "_" in name:
        return tuple(name.split("_"))
    return name


def get_sections(patients, testpatients):
    train_patients = []
    test_patients = []
    for (i, p) in enumerate(patients):
        for s in patients[p]:
            if p in testpatients:
                test_patients.append((p, s))
            else:
                train_patients.append((p, s))

    print('Train patients: ', train_patients)
    print('Test patients: ', test_patients)

    return train_patients, test_patients


def cv_split(patients, cv_folds):
    fold = [patients[f::cv_folds] for f in range(cv_folds)]
    for f in range(cv_folds):
        print("Fold #{}".format(f))
        train = [fold[i] for i in range(5) if i != f]
        train = [i for j in train for i in j]
        test = fold[f]
    return train, test


class LRScheduler():
    """
    Learning rate scheduler. If the validation loss does not decrease for the
    given number of `patience` epochs, then the learning rate will decrease by
    by given `factor`.
    """

    def __init__(
            self, optimizer, patience=5, min_lr=1e-6, factor=0.1
    ):
        """
        new_lr = old_lr * factor
        :param optimizer: the optimizer we are using
        :param patience: how many epochs to wait before updating the lr
        :param min_lr: least lr value to reduce to while updating
        :param factor: factor by which the lr should be updated
        """
        self.optimizer = optimizer
        self.patience = patience
        self.min_lr = min_lr
        self.factor = factor
        self.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=self.patience,
            factor=self.factor,
            min_lr=self.min_lr
        )

    def __call__(self, val_loss):
        self.lr_scheduler.step(val_loss)


class EarlyStopping():
    """
    Early stopping to stop the training when the loss does not improve after
    certain epochs.
    """

    def __init__(self, patience=10, min_delta=0):
        """
        :param patience: how many epochs to wait before stopping when loss is
               not improving, ## was originally set to 20
        :param min_delta: minimum difference between new loss and old loss for
               new loss to be considered as an improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):  # only if there is one better than others in patience epoch, stop, model.checkpoint can save the best
        if self.best_loss == None:
            self.best_loss = val_loss
        elif self.best_loss - val_loss > self.min_delta:
            self.best_loss = val_loss
            self.counter=0
        elif self.best_loss - val_loss < self.min_delta:
            self.counter += 1
            print(f"INFO: Early stopping counter {self.counter} of {self.patience}")
            if self.counter >= self.patience:
                print('INFO: Early stopping')
                self.early_stop = True


# main program

def run_spatial(args=None):
    ### Seed ###
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ### Split patients into train/test ###
    patients = sorted(get_spatial_patients().keys())
    holdout_patients = ["BC23903"]
    train_patients = [p for p in patients if p not in holdout_patients]

    print("Train patients: ", train_patients)
    print("Test patients: ", holdout_patients)
    print("Parameters: ", args)

    # Setup data + model
    model, train_loader, holdout_loader, optim, _, criterion = setup(
        train_patients, holdout_patients, args, device
    )

    # ---- Train with early stopping ----
    model, best_epoch, best_val_loss, best_val_mae, best_val_rmse, best_val_acc= train_with_early_stopping(
        model, train_loader, holdout_loader, optim, criterion, device, args
    )

    # ---- Final Test with Best Model ----
    print(f"\nEvaluating best model (epoch {best_epoch}) on test set...")
    test_loss = test(model, holdout_loader, criterion, device, args, epoch="best")
    
    metrics ={      
        "model": args.model,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "learning_rate_head": args.learning_rate_head,
        "learning_rate_backbone": args.learning_rate_backbone,
        "aux_weight": getattr(args, 'aux_weight', 0),       
        "weight_decay": args.weight_decay,
        "batch": args.batch,
        "patience": args.patience,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_mae": best_val_mae,
        "best_val_rmse": best_val_rmse,
        "best_val_acc": best_val_acc,
        **test_loss
    }

    # 1. Setup paths
    output_dir = "RESULTS"
    os.makedirs(output_dir, exist_ok=True)

    if getattr(args, 'aux_weight', 0) != 0:
        filename = "dino_results.csv"
    else:
        filename = "dino_results_no_aux.csv"

    full_path = os.path.join(output_dir, filename)

    # 2. Create DataFrame for the NEW data
    new_df = pd.DataFrame([metrics])

    # 3. Smart Update Logic
    if os.path.isfile(full_path):
        try:
            # A. Read the existing CSV
            existing_df = pd.read_csv(full_path)
            
            # B. Concatenate (This automatically handles aligning columns and filling NaNs)
            # sort=False ensures we don't mess up the original column order
            combined_df = pd.concat([existing_df, new_df], ignore_index=True, sort=False)
            
            # C. Overwrite the file with the updated data
            combined_df.to_csv(full_path, index=False)
            print(f"Success: Updated {full_path} with new data and columns.")
            
        except Exception as e:
            print(f"[ERROR] Could not update {full_path}: {e}")
    else:
        # If file doesn't exist yet, just write the new data
        new_df.to_csv(full_path, index=False)
        print(f"Success: Created new file {full_path}")

    return {
        "model": args.model,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "learning_rate_head": args.learning_rate_head,
        "learning_rate_backbone": args.learning_rate_backbone,
        "aux_weight": getattr(args, 'aux_weight', 0),       
        "weight_decay": args.weight_decay,
        "batch": args.batch,
        "patience": args.patience,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_mae": best_val_mae,
        "best_val_rmse": best_val_rmse,
        "best_val_acc": best_val_acc,
        **test_loss
    }
    



if __name__ == "__main__":
    
    print('start')
    parser = argparse.ArgumentParser(description="Process the paths.")

    parser.add_argument(
        "--seed", 
        type=int, 
        default=0, 
        help="seed for reproduction"
    )

    parser.add_argument(
        "--cv_fold",
        type=int,
        default=5,
        help="cv fold for cross-validation",
    )

    parser.add_argument(
        "--batch", 
        type=int, 
        default=32, 
        help="training batch size"
    )
        
    parser.add_argument(
        "--learning_rate", 
        type=float, 
        default=1e-3, 
        help="learning rate"
    )

    parser.add_argument(
        "--learning_rate_head", 
        type=float, 
        default=1e-3, 
        help="learning rate for head"
    )

    parser.add_argument(
        "--learning_rate_backbone", 
        type=float, 
        default=3e-6, 
        help="learning rate for backbone"
    )

    parser.add_argument(
        "--weight_decay", 
        type=float, 
        default=1e-4, 
        help="weight decay"
    )

    parser.add_argument(
        "--cv_epochs",
        type=int,
        default=50,
        help="number of cross-validation epochs",
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="number of epochs with no improvement before early stopping"
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="number of workers for dataloader",
    )

    parser.add_argument(
        "--window",
        type=int,
        default=224,
        help="window size",
    )  # try 128 150 224 299 512 (smaller, normal, and bigger)

    parser.add_argument(
        "--resolution",
        type=int,
        default=224,
        help="resolution",
    )  # try

    parser.add_argument(
        "--model",
        type=str,
        default="dinov3_small_FT",
        help="choose different model",
    )  
    # 'vit_7b_patch16_dinov3', 'vit_base_patch16_dinov3', 'vit_base_patch16_dinov3_qkvb', 
    # 'vit_huge_plus_patch16_dinov3', 'vit_huge_plus_patch16_dinov3_qkvb', 
    # 'vit_large_patch16_dinov3', 'vit_large_patch16_dinov3_qkvb', 
    # 'vit_small_patch16_dinov3', 'vit_small_patch16_dinov3_qkvb', 'vit_small_plus_patch16_dinov3', 'vit_small_plus_patch16_dinov3_qkvb'

    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="use ImageNet pretrained model?",
    )

    parser.add_argument(
        "--finetuning",
        type=str,
        default=None,
        help="use ImageNet pretrained model with fine tuning fcs?",
    )

    parser.add_argument(
        "--gene_filter",
        default=250,
        type=int,
        help="specific predicted main genes (defalt use all the rest for aux tasks)",
    )

    parser.add_argument(
        "--aux_ratio",
        default=1,
        type=float,
        help="specific the number of aux genes",
    )

    parser.add_argument(
        "--aux_weight",
        default=0,
        type=float,
        help="specific the loss weight of aux genes",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="number of epochs",
    )

    parser.add_argument(
        "--pred_root",
        type=str,
        default="/gpfs/home6/psnoek/base_line_no_aux/",
        help="root for prediction outputs",
    )
    parser.add_argument(
        "--run_all",
        action="store_true",
        help='If set, train and evaluate all architectures instead of one.'
    )



    parser.add_argument("--debug", action="store_true", help="debug")
    parser.add_argument("-f")
    args = parser.parse_args()

    # set different log name

    pathlib.Path(os.path.dirname(args.pred_root)).mkdir(parents=True, exist_ok=True)
    metrics = run_spatial(args)
    print("single run metrics:", metrics)