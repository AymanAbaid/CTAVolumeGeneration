import os
import shutil
import tempfile
import matplotlib

matplotlib.use("Agg")  # Forces non-interactive, file-based plotting

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from monai import transforms
from monai.apps import DecathlonDataset
from monai.config import print_config
from monai.data import DataLoader
from monai.utils import first, set_determinism
from torch.amp import GradScaler, autocast
from torch.nn import L1Loss
from tqdm import tqdm
import numpy as np 
from generative.inferers import LatentDiffusionInferer
from generative.losses import PatchAdversarialLoss, PerceptualLoss
from generative.networks.nets import AutoencoderKL, DiffusionModelUNet, PatchDiscriminator
from generative.networks.schedulers import DDPMScheduler
import random
import lpips
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips
from tqdm import tqdm
from torchvision.models import inception_v3
import torch.nn.functional as F
from scipy.linalg import sqrtm
# print_config()
import os
import torch
import nibabel as nib
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips
from tqdm import tqdm
from torchvision.models import inception_v3
import torch.nn.functional as F
from scipy.linalg import sqrtm
from pytorch_msssim import ms_ssim  # <-- changed import
from monai.transforms import Compose, LoadImaged, Lambdad, EnsureChannelFirstd, Orientationd, Resized, Spacingd, CenterSpatialCropd, SpatialPadD, ScaleIntensityRangePercentilesd, EnsureTyped

batch_size = 2
target_size = (128, 128,64)
output_path='/home/ma_farooq/Ayman/VolumeGeneration/output/run128_1/' 
os.makedirs(output_path,exist_ok=True)


device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
print(f"Using {device}")
# for reproducibility purposes set a seed
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)
random.seed(42)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
train_transforms = Compose([
    # 1. Load image
    LoadImaged(keys=["image"]),

    # 2. Ensure channel-first
    EnsureChannelFirstd(keys=["image"]),

    # 3. Resample to isotropic spacing
    Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode="bilinear"),

    # 4. Resize while preserving aspect ratio
    #    scale largest axis to target, keep relative proportions
    Resized(keys=["image"], spatial_size=target_size, mode="trilinear"),

    # 5. Pad smaller axes to target size
    SpatialPadD(keys=["image"], spatial_size=target_size, mode="constant", constant_values=0),

    # 6. Intensity normalization
    ScaleIntensityRangePercentilesd(keys=["image"], lower=0, upper=99.5, b_min=0, b_max=1),
    # 7. Convert to PyTorch tensor
    EnsureTyped(keys=["image"]),
])


####-----------------------------------------------------------------------------------------------------------------------------------------
####------------------------------------------------Evlaute the quality of generated smaples------------------------------=------------
####------------------------------------------------------------------------------------------------------------------------------------------

num_samples=50

# skipping MS-SSIM as it expects at least 160×160 in the last two dimensions (height × width).
# ==============================
# CONFIG
# ==============================
real_dir = r'/home/ma_farooq/Ayman/Data/all/unconditional_test' 
gen_dir =  output_path
output_csv =  os.path.join(output_path,"volume_metrics.csv" )         
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size_fid = 4  # for FID computation

# Load LPIPS
lpips_model = lpips.LPIPS(net='alex').to(device)

# Load InceptionV3 for FID
inception_model = inception_v3(pretrained=True, transform_input=False).to(device)
inception_model.eval()

# ==============================
# HELPER FUNCTIONS
# ==============================


def load_nifti_preprocessed(path):
    data = {"image": path}
    data = train_transforms(data)
    return data["image"].squeeze().numpy()  # convert to 3D numpy

def load_nifti(path):
    vol = nib.load(path).get_fdata().astype(np.float32)
    vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)
    return vol

def compute_metrics(real_vol, gen_vol):
    """Compute PSNR, SSIM, LPIPS, MS-SSIM for two 3D volumes."""
    assert real_vol.shape == gen_vol.shape, f"Shape mismatch: {real_vol.shape} vs {gen_vol.shape}"

    ssim_vals, psnr_vals, lpips_vals, msssim_vals = [], [], [], []

    for z in range(real_vol.shape[2]):  # depth along last axis
        real_slice = real_vol[:, :, z]
        gen_slice = gen_vol[:, :, z]

        # SSIM & PSNR
        ssim_vals.append(ssim(real_slice, gen_slice, data_range=1.0))
        psnr_vals.append(psnr(real_slice, gen_slice, data_range=1.0))

        # Convert slices to 4D tensors [B, C, H, W] for LPIPS & MS-SSIM
        real_t = torch.tensor(real_slice).unsqueeze(0).unsqueeze(0).to(device)
        gen_t = torch.tensor(gen_slice).unsqueeze(0).unsqueeze(0).to(device)

        # Repeat to 3 channels for LPIPS
        real_lpips = real_t.repeat(1, 3, 1, 1)
        gen_lpips = gen_t.repeat(1, 3, 1, 1)
        lpips_vals.append(lpips_model(real_lpips, gen_lpips).item())

        # MS-SSIM (PyTorch version expects [B, C, H, W])
        # msssim_vals.append(ms_ssim(real_t, gen_t, data_range=1.0).item())

    return np.mean(ssim_vals), np.mean(psnr_vals), np.mean(lpips_vals), np.mean(msssim_vals)

def get_activations(vol_list):
    acts = []
    with torch.no_grad():
        for vol in vol_list:
            for z in range(vol.shape[2]):
                img = torch.tensor(vol[:, :, z]).unsqueeze(0).repeat(3,1,1).unsqueeze(0).to(device)
                img = F.interpolate(img, size=(299, 299), mode='bilinear', align_corners=False)
                pred = inception_model(img)
                acts.append(pred.cpu().numpy().reshape(-1))
    return np.array(acts)

def compute_fid(real_vols, gen_vols):
    real_acts = get_activations(real_vols)
    gen_acts = get_activations(gen_vols)
    mu1, sigma1 = np.mean(real_acts, axis=0), np.cov(real_acts, rowvar=False)
    mu2, sigma2 = np.mean(gen_acts, axis=0), np.cov(gen_acts, rowvar=False)
    fid = np.sum((mu1 - mu2)**2) + np.trace(sigma1 + sigma2 - 2*sqrtm(sigma1 @ sigma2))
    return np.real(fid)

# ==============================
# MAIN EVALUATION LOOP
# ==============================
num_samples_to_evaluate=num_samples
real_files = sorted([f for f in os.listdir(real_dir) if f.endswith(".nii.gz")])[:num_samples_to_evaluate]
gen_files = sorted([f for f in os.listdir(gen_dir) if f.endswith(".nii.gz")])[:num_samples_to_evaluate]

assert len(real_files) == len(gen_files), "Mismatch in number of volumes!"

records = []
real_vols_all, gen_vols_all = [], []

for rf, gf in tqdm(zip(real_files, gen_files), total=len(real_files), desc="Evaluating volumes"):
    real_vol = load_nifti_preprocessed(os.path.join(real_dir, rf))
    gen_vol = load_nifti(os.path.join(gen_dir, gf))

    # print(' real vol shape', real_vol.shape)
    # print(' gen vol shape', gen_vol.shape)

    ssim_val, psnr_val, lpips_val, msssim_val = compute_metrics(real_vol, gen_vol)

    records.append({
        "volume_name": rf,
        "SSIM": ssim_val,
        "PSNR_dB": psnr_val,
        "LPIPS": lpips_val,
    })

    real_vols_all.append(real_vol)
    gen_vols_all.append(gen_vol)

# Compute FID for entire dataset
fid_value = compute_fid(real_vols_all, gen_vols_all)
print(f"\nFID score: {fid_value:.4f}")

# Convert to DataFrame
df = pd.DataFrame(records)

# Add dataset averages
df.loc[len(df)] = {
    "volume_name": "MEAN",
    "SSIM": df["SSIM"].mean(),
    "PSNR_dB": df["PSNR_dB"].mean(),
    "LPIPS": df["LPIPS"].mean(),
    # "MS-SSIM": df["MS-SSIM"].mean()
}
df.loc[len(df)] = {
    "volume_name": "FID",
    "SSIM": np.nan,
    "PSNR_dB": np.nan,
    "LPIPS": np.nan,
    # "MS-SSIM": np.nan,
    "FID": fid_value
}


print(f"SSIM mean: {df['SSIM'][:-2].mean():.4f}")
print(f"PSNR mean: {df['PSNR_dB'][:-2].mean():.4f} dB")
print(f"LPIPS mean: {df['LPIPS'][:-2].mean():.4f}")

# Save to CSV
df.to_csv(output_csv, index=False)
print(f"\nResults saved to: {output_csv}")
print(df.tail())

