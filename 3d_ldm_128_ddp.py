######################################## Set up imports
import os

# Set environment variables
os.environ['NCCL_DEBUG'] = 'INFO'
os.environ['NCCL_IB_DISABLE'] = '1'
os.environ['NCCL_P2P_DISABLE'] = '1'
os.environ['NCCL_SOCKET_IFNAME'] = 'ens6f0np0'  # replace with your network interface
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
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd
from monai.transforms import Spacingd, Resize, SpatialPadD,ScaleIntensityRanged, ScaleIntensityRangePercentilesd, EnsureTyped,Resized
from monai.data import CacheDataset, DataLoader, PersistentDataset
from glob import glob
import sys
# ---------- DDP setup ----------
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

def setup_ddp():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    return local_rank
local_rank = setup_ddp()
rank = dist.get_rank()
world_size = dist.get_world_size()
device = torch.device(f"cuda:{local_rank}")
if rank == 0:
    print(f"DDP: world_size={world_size}, local_rank={local_rank}, device={device}")


# ---------- seeds (rank-specific) ----------
seed = 42
torch.manual_seed(seed + rank)
torch.cuda.manual_seed_all(seed + rank)
np.random.seed(seed + rank)
random.seed(seed + rank)

######################################### Configuration
batch_size = 2
target_size = (128, 128,64)
output_path='/home/ma_farooq/Ayman/VolumeGeneration/output/run128_1/' 
os.makedirs(output_path,exist_ok=True)
LATENT_CHANNELS=3


######################################### Data Loading

#################Sanity Check
import nibabel as nib
img = nib.load(r"/home/ma_farooq/Ayman/Data/all/unconditional_train/13_image.nii.gz")
print('Image is of shape ',img.shape)

print(' Target Size', target_size)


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


train_images = sorted(glob(r"/home/ma_farooq/Ayman/Data/all/unconditional_train/*.nii.gz"))
val_images = sorted(glob(r"/home/ma_farooq/Ayman/Data/all/unconditional_test/*.nii.gz"))


# Create dictionaries for MONAI
train_dicts = [{"image": img} for img in train_images]
val_dicts = [{"image": img} for img in val_images]

print(f"Training samples found: {len(train_dicts)}")
print(f"Validation samples found: {len(val_dicts)}")
print("Example train paths:", train_dicts[:2])
print("Example val paths:", val_dicts[:2])

train_ds = PersistentDataset(data=train_dicts, transform=train_transforms,
                            cache_dir=os.path.join("./cache_train_128", str(rank)))
val_ds = PersistentDataset(data=val_dicts, transform=train_transforms,
                           cache_dir=os.path.join("./cache_val_128", str(rank)))

train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)

# smaller num_workers per process depending on CPU cores
workers_per_proc = 0
train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=train_sampler,
                          num_workers=workers_per_proc, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=batch_size, sampler=val_sampler,
                        num_workers=workers_per_proc, drop_last=True)
# Quick sanity check
print(f"Train Image shape {train_ds[5]['image'].shape}")
print(f"Val Image shape {val_ds[0]['image'].shape}")


####-------------------------------------------------------------------- Visualise examples from the training set


# Get a sample
check_data = first(train_loader)
img = check_data["image"][0, 0].cpu().numpy()  # -> shape (H, W, D)

H, W, D = img.shape
print(f"Image shape: H={H}, W={W}, D={D}")

# Choose mid-slices
axial_slice    = img[:, :, D // 2]   # XY at mid-Z
coronal_slice  = img[:, W // 2, :]   # XZ at mid-Y
sagittal_slice = img[H // 2, :, :]   # YZ at mid-X

# Plot
fig, axs = plt.subplots(1, 3, figsize=(12, 4))

axs[0].imshow(sagittal_slice.T, cmap="gray", origin="lower")
axs[0].set_title("Sagittal (YZ)")
axs[0].axis("off")

axs[1].imshow(coronal_slice.T, cmap="gray", origin="lower")
axs[1].set_title("Coronal (XZ)")
axs[1].axis("off")

axs[2].imshow(axial_slice.T, cmap="gray", origin="lower")
axs[2].set_title("Axial (XY)")
axs[2].axis("off")

plt.tight_layout()
# plt.show()
plt.savefig(os.path.join(output_path,'training_sample_views.png'))
plt.close() 

print('Image saved')
####-------------------------------------------------------------------- Autoencoder KL
autoencoder = AutoencoderKL(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,
    num_channels=(64, 128, 256),
    latent_channels=LATENT_CHANNELS,  # or 16
    num_res_blocks=2,
    norm_num_groups=16,
    attention_levels=(False, False, True),  # optional: add more attention
).to(device)
print('autoencoder initialized')



# After stage 3, the encoder outputs (D/8, H/8, W/8, 64), then it projects down to your latent_channels = 3 — that’s the actual latent tensor the LDM will use. This is where most anatomical detail is lost:
# you go from 64 feature maps down to 3 latent maps at 1/8 spatial resolution.


discriminator = PatchDiscriminator(spatial_dims=3, num_layers_d=3, num_channels=32, in_channels=1, out_channels=1).to(device)
discriminator = torch.nn.SyncBatchNorm.convert_sync_batchnorm(discriminator)

# ---------- wrap models in DDP ----------
autoencoder = DDP(autoencoder, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
discriminator = DDP(discriminator, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

# Synchronize all ranks before training starts
dist.barrier()
if rank == 0:
    print("DDP setup complete, starting training...")
####-------------------------------------------------------------------- Define losses
l1_loss = L1Loss()
adv_loss = PatchAdversarialLoss(criterion="least_squares")
loss_perceptual = PerceptualLoss(spatial_dims=3, network_type="squeeze", is_fake_3d=True, fake_3d_ratio=0.2)
loss_perceptual.to(device)


def KL_loss(z_mu, z_sigma):
    kl_loss = 0.5 * torch.sum(z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2)) - 1, dim=[1, 2, 3, 4])
    return torch.sum(kl_loss) / kl_loss.shape[0]


adv_weight = 0.01
perceptual_weight = 0.001
kl_weight = 1e-6


optimizer_g = torch.optim.Adam(params=autoencoder.parameters(), lr=1e-4)
optimizer_d = torch.optim.Adam(params=discriminator.parameters(), lr=1e-4)

####-------------------------------------------------------------------- Print Latent Shape
# target_size = (128, 128,64)

x = torch.randn(1, 1, target_size[0], target_size[1], target_size[2]).to(device)

with torch.no_grad():
    z_mu, z_logvar = autoencoder.module.encode(x)   # tuple: mean and log-variance
    std = torch.exp(0.5 * z_logvar)
    eps = torch.randn_like(std)
    z = z_mu + eps * std   # reparameterization trick

print("Latent shape:", z.shape)

# ---------- helper to average scalar across all processes ----------
def average_reduce(tensor):
    """Averages a scalar tensor across all ranks and returns it on each rank."""
    if not torch.is_tensor(tensor):
        tensor = torch.tensor(tensor, device=device)
    with torch.no_grad():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor /= world_size
    return tensor

# ---------- Training AE ----------
n_epochs = 100
autoencoder_warm_up_n_epochs = 5

epoch_recon_loss_list = []
epoch_gen_loss_list = []
epoch_disc_loss_list = []
print(f"[Rank {rank}] total epoch {n_epochs}", flush=True)

for epoch in range(n_epochs):
    train_sampler.set_epoch(epoch)  # important for shuffling
    autoencoder.module.train()
    discriminator.module.train()

    epoch_loss = 0.0
    gen_epoch_loss = 0.0
    disc_epoch_loss = 0.0
    print(f"[Rank {rank}] Starting epoch {epoch}", flush=True)

    # rank 0 uses tqdm
    if rank == 0:
        data_iter = tqdm(enumerate(train_loader), total=len(train_loader),
                         ncols=110, desc=f"Epoch {epoch}", file=sys.stdout, dynamic_ncols=True)
    else:
        data_iter = enumerate(train_loader)

    for step, batch in data_iter:
        images = batch["image"].to(device)

        # ---------- Generator ----------
        optimizer_g.zero_grad(set_to_none=True)
        reconstruction, z_mu, z_sigma = autoencoder(images)
        kl_loss_val = KL_loss(z_mu, z_sigma)

        recons_loss_val = l1_loss(reconstruction.float(), images.float())
        p_loss_val = loss_perceptual(reconstruction.float(), images.float())
        loss_g = recons_loss_val + kl_weight * kl_loss_val + perceptual_weight * p_loss_val

        if epoch > autoencoder_warm_up_n_epochs:
            logits_fake = discriminator(reconstruction.contiguous().float())[-1]
            generator_loss_val = adv_loss(logits_fake, target_is_real=True, for_discriminator=False)
            loss_g += adv_weight * generator_loss_val

        loss_g.backward()
    
        optimizer_g.step()

        # ---------- Discriminator ----------
        if epoch > autoencoder_warm_up_n_epochs:
            optimizer_d.zero_grad(set_to_none=True)
            logits_fake = discriminator(reconstruction.detach().contiguous())[-1]
            loss_d_fake_val = adv_loss(logits_fake, target_is_real=False, for_discriminator=True)
            logits_real = discriminator(images.detach().contiguous())[-1]
            loss_d_real_val = adv_loss(logits_real, target_is_real=True, for_discriminator=True)
            discriminator_loss_val = (loss_d_fake_val + loss_d_real_val) * 0.5
            loss_d = adv_weight * discriminator_loss_val
            loss_d.backward()
            optimizer_d.step()

        # ---------- Reduce for logging ----------
        r_recons_loss = average_reduce(recons_loss_val.detach())
        epoch_loss += r_recons_loss.item()

        if epoch > autoencoder_warm_up_n_epochs:
            r_gen_loss = average_reduce(generator_loss_val.detach())
            r_disc_loss = average_reduce(discriminator_loss_val.detach())
            gen_epoch_loss += r_gen_loss.item()
            disc_epoch_loss += r_disc_loss.item()

        # ---------- tqdm logging (only rank 0) ----------
        if rank == 0:
            data_iter.set_postfix({
                "recons_loss": epoch_loss / (step + 1),
                "gen_loss": gen_epoch_loss / (step + 1) if epoch > autoencoder_warm_up_n_epochs else 0.0,
                "disc_loss": disc_epoch_loss / (step + 1) if epoch > autoencoder_warm_up_n_epochs else 0.0,
            })

    # ---------- epoch-level logging ----------
    if rank == 0:
        epoch_recon_loss_list.append(epoch_loss / (step + 1))
        epoch_gen_loss_list.append(gen_epoch_loss / (step + 1))
        epoch_disc_loss_list.append(disc_epoch_loss / (step + 1))
        print(f"[Epoch {epoch}] recon_loss: {epoch_recon_loss_list[-1]:.6f} | "
              f"gen_loss: {epoch_gen_loss_list[-1]:.6f} | "
              f"disc_loss: {epoch_disc_loss_list[-1]:.6f}", flush=True)

# ---------- Save checkpoint ----------
dist.barrier()
if rank == 0:
    torch.save(autoencoder.module.state_dict(), os.path.join(output_path, "AE_unconditionalTrain.pth"))

####-----------------------------------------------------------------------------------------------------------------------------------------
####------------------------------------------------------------ Evaluating quality of reconstruction (DDP-friendly)--------------=------------
####------------------------------------------------------------------------------------------------------------------------------------------

loss_fn_alex = lpips.LPIPS(net='alex').to(device)
loss_fn_alex = DDP(loss_fn_alex, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

autoencoder.module.eval()
loss_fn_alex.module.eval()

ssim_scores, psnr_scores, lpips_scores = [], [], []

with torch.no_grad():
    for batch in val_loader:
        images = batch["image"].to(device)
        recon, _, _ = autoencoder.module(images)

        img_np = images.cpu().numpy()
        recon_np = recon.cpu().numpy()

        # SSIM & PSNR
        if img_np.ndim == 4:  # [B, 1, H, W]
            for i in range(img_np.shape[0]):
                dr = 1.0 if img_np[i].max() <= 1.0 else 255.0
                ssim_scores.append(ssim(img_np[i,0], recon_np[i,0], data_range=dr))
                psnr_scores.append(psnr(img_np[i,0], recon_np[i,0], data_range=dr))
        elif img_np.ndim == 5:  # [B, 1, D, H, W]
            for i in range(img_np.shape[0]):
                for d in range(img_np.shape[2]):  # slice-wise
                    dr = 1.0 if img_np[i].max() <= 1.0 else 255.0
                    ssim_scores.append(ssim(img_np[i,0,d], recon_np[i,0,d], data_range=dr))
                    psnr_scores.append(psnr(img_np[i,0,d], recon_np[i,0,d], data_range=dr))

        # LPIPS (middle slice for 3D)
        if images.ndim == 4:  # 2D
            img_lpips = images.repeat(1, 3, 1, 1)
            recon_lpips = recon.repeat(1, 3, 1, 1)
        elif images.ndim == 5:  # 3D
            mid = images.shape[2] // 2
            img_lpips = images[:, :, mid].repeat(1, 3, 1, 1)
            recon_lpips = recon[:, :, mid].repeat(1, 3, 1, 1)
        lpips_scores.append(loss_fn_alex(img_lpips, recon_lpips).mean().item())

# Convert to tensors for DDP averaging
mean_ssim = average_reduce(torch.tensor(np.mean(ssim_scores), device=device))
mean_psnr = average_reduce(torch.tensor(np.mean(psnr_scores), device=device))
mean_lpips = average_reduce(torch.tensor(np.mean(lpips_scores), device=device))

if rank == 0:
    print('\n\n\n----------------------Evaluating quality of reconstruction-----------------------\n\n\n')
    print(f"Mean SSIM: {mean_ssim:.4f}")
    print(f"Mean PSNR: {mean_psnr:.2f} dB")
    print(f"Mean LPIPS: {mean_lpips:.4f}")

# ####-------------------------------------------------------------------- Latent Shape -------------------------------------------------
# target_size = (96, 96, 32)
# x = torch.randn(1, 1, 96, 96, 32).to(device)
x = torch.randn(1, 1, target_size[0], target_size[1], target_size[2]).to(device)

with torch.no_grad():
    z_mu, z_logvar = autoencoder.module.encode(x)   # tuple: mean and log-variance
    std = torch.exp(0.5 * z_logvar)
    eps = torch.randn_like(std)
    z = z_mu + eps * std   # reparameterization trick

print("\n\n Latent shape: ", z.shape , '\n\n')
Z_shape=z.shape

####-----------------------------------------------------------------------------------------------------------------------------------------
####-------------------------------------------------------------------- Plotting losses/visualze reconstrcuction --------------=------------
####------------------------------------------------------------------------------------------------------------------------------------------

plt.style.use("ggplot")
plt.title("Learning Curves", fontsize=20)
plt.plot(epoch_recon_loss_list)
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)
plt.xlabel("Epochs", fontsize=16)
plt.ylabel("Loss", fontsize=16)
# plt.legend(prop={"size": 14})
plt.savefig(os.path.join(output_path,'AE_learnin_curve.png'))
plt.close() 


plt.title("Adversarial Training Curves", fontsize=20)
plt.plot(epoch_gen_loss_list, color="C0", linewidth=2.0, label="Generator")
plt.plot(epoch_disc_loss_list, color="C1", linewidth=2.0, label="Discriminator")
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)
plt.xlabel("Epochs", fontsize=16)
plt.ylabel("Loss", fontsize=16)
# plt.legend(prop={"size": 14})
plt.savefig(os.path.join(output_path , 'Adverserial_training_curve.png'))
plt.close() 

# Plot axial, coronal and sagittal slices of a training sample
idx = 0
img = reconstruction[idx, 0].detach().cpu().numpy()
fig, axs = plt.subplots(nrows=1, ncols=3)
for ax in axs:
    ax.axis("off")
ax = axs[0]
ax.imshow(img[..., img.shape[2] // 2], cmap="gray")
ax = axs[1]
ax.imshow(img[:, img.shape[1] // 2, ...], cmap="gray")
ax = axs[2]
ax.imshow(img[img.shape[0] // 2, ...], cmap="gray")



# Get a batch from the dataloader
check_data = first(train_loader)
idx = 0

# Extract the first volume in the batch (shape: [C, D, H, W])
img = check_data["image"][idx, 0]  # Shape: (D, H, W)

# Plot and save sagittal, coronal, axial slices
fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(12, 4))
for ax in axs:
    ax.axis("off")

# Sagittal slice (X-plane)
axs[0].imshow(img[..., img.shape[2] // 2], cmap="gray")
axs[0].set_title("Sagittal")

# Coronal slice (Y-plane)
axs[1].imshow(img[:, img.shape[1] // 2, :], cmap="gray")
axs[1].set_title("Coronal")

# Axial slice (Z-plane)
axs[2].imshow(img[img.shape[0] // 2, :, :], cmap="gray")
axs[2].set_title("Axial")

# Save figure to file
plt.tight_layout()
plt.savefig(os.path.join(output_path ,'reconstructed_images.png'), dpi=300, bbox_inches="tight")
plt.close() 


####-----------------------------------------------------------------------------------------------------------------------------------------
####-----------------------------------------------------------------------------------------------------------------------------------------
####-----------------------------------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def compute_latent_std(dataloader, autoencoder, device):
    s2, n = 0.0, 0
    for batch in dataloader:
        x = batch["image"].to(device)
        z = autoencoder.module.encode_stage_2_inputs(x)
        s2 += z.pow(2).mean().item()
        n += 1
    return (s2 / n) ** 0.5

# with torch.no_grad():
#     with autocast(enabled=True):
#         z = autoencoder.encode_stage_2_inputs(check_data["image"].to(device))

# print(f"Scaling factor set to {1/torch.std(z)}")
# scale_factor = 1 / torch.std(z)


latent_std = compute_latent_std(train_loader, autoencoder, device)
scale_factor = 1.0 / latent_std
print("Fixed scale_factor:", scale_factor)
####-----------------------------------------------------------------------------------------------------------------------------------------
####-------------------------------------------------------------------- Diffusion Model ---------------------------------------=------------
####------------------------------------------------------------------------------------------------------------------------------------------
unet = DiffusionModelUNet(
    spatial_dims=3,
    in_channels=LATENT_CHANNELS,
    out_channels=LATENT_CHANNELS,
    num_res_blocks=3,
    num_channels=(64, 128, 256, 512),
    attention_levels=(False, True, True, True),
    num_head_channels=(0, 64, 64, 64)
).to(device)

# DDP wrapper
unet = DDP(unet, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)


scheduler = DDPMScheduler(num_train_timesteps=1500, schedule="scaled_linear_beta", beta_start=0.0005, beta_end=0.02)

inferer = LatentDiffusionInferer(scheduler, scale_factor=scale_factor)

optimizer_diff = torch.optim.Adam(params=unet.parameters(), lr=1e-4)



# ### Train diffusion model
# a diffusion U-Net (with attention)
n_epochs = 150
epoch_loss_list = []
scaler = GradScaler()

# autoencoder.eval()  # encoder frozen during diffusion training

for epoch in range(n_epochs):
    train_sampler.set_epoch(epoch)
    unet.train()
    epoch_loss = 0

    if rank == 0:
        progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), ncols=70, desc=f"Epoch {epoch}")
    else:
        progress_bar = enumerate(train_loader)

    for step, batch in progress_bar:
        images = batch["image"].to(device)
        optimizer_diff.zero_grad(set_to_none=True)

        with autocast(device_type="cuda", enabled=True):
            z = autoencoder.module.encode_stage_2_inputs(images)
            noise = torch.randn_like(z).to(device)
            timesteps = torch.randint(
                0, inferer.scheduler.num_train_timesteps, (images.shape[0],), device=images.device
            ).long()

            noise_pred = inferer(
                inputs=images,
                autoencoder_model=autoencoder.module,
                diffusion_model=unet.module,
                noise=noise,
                timesteps=timesteps
            )

            loss = F.mse_loss(noise_pred.float(), noise.float())

        scaler.scale(loss).backward()
        scaler.step(optimizer_diff)
        scaler.update()

        # DDP: average loss across ranks for logging
        avg_loss = average_reduce(loss.detach())
        epoch_loss += avg_loss.item()

        if rank == 0:
            progress_bar.set_postfix({"loss": epoch_loss / (step + 1)})

    epoch_loss_list.append(epoch_loss / (step + 1))


dist.barrier()
if rank == 0:
    torch.save(unet.module.state_dict(), os.path.join(output_path,"unet_unconditionalTrain.pth"))



plt.plot(epoch_loss_list, label="Training Loss")   # add a label for legend
plt.title("Learning Curves", fontsize=20)
plt.yticks(fontsize=12)
plt.xticks(fontsize=12)
plt.xlabel("Epochs", fontsize=16)
plt.ylabel("Loss", fontsize=16)
plt.legend(prop={"size": 14})
plt.savefig(os.path.join(output_path,"DM_training_loss.png"), dpi=300, bbox_inches="tight")
plt.close() 

####-----------------------------------------------------------------------------------------------------------------------------------------
####-------------------------------------------------------------------- Visualise synthetic data ---------------------------------------=------------
####------------------------------------------------------------------------------------------------------------------------------------------
from torch.amp import autocast


NUM_INFERENCE_STEPS=1500

# torch.cuda.empty_cache()
autoencoder.module.eval()
unet.module.eval()
noise_shape=Z_shape
scheduler.set_timesteps(num_inference_steps=NUM_INFERENCE_STEPS)


with torch.no_grad():
    with autocast(device_type='cuda:1', dtype=torch.float16):
        noise = torch.randn(noise_shape, device=device)
        print('\n Noise Shape for Generation:', noise_shape,'\n' )
        synthetic_images = inferer.sample(
            input_noise=noise, autoencoder_model=autoencoder.module, diffusion_model=unet.module, scheduler=scheduler
        )

idx = 0
img = synthetic_images[idx, 0].detach().cpu().numpy()  # images
print('\n\n\n\n Synthetic Volume Shape:', img.shape,'\n\n\n\n' )

fig, axs = plt.subplots(nrows=1, ncols=3)
for ax in axs:
    ax.axis("off")
ax = axs[0]
ax.imshow(img[..., img.shape[2] // 2], cmap="gray")
ax = axs[1]
ax.imshow(img[:, img.shape[1] // 2, ...], cmap="gray")
ax = axs[2]
ax.imshow(img[img.shape[0] // 2, ...], cmap="gray")

plt.savefig(os.path.join(output_path, "synthetic_slices.png"), dpi=150, bbox_inches='tight', pad_inches=0)
plt.close(fig)
####-----------------------------------------------------------------------------------------------------------------------------------------
####-------------------------------------------------------------------- Save synthetic data ---------------------------------------=------------
####------------------------------------------------------------------------------------------------------------------------------------------

num_samples = 50  # number of synthetic volumes to generate
# autoencoder.eval()
# unet.eval()

# scheduler.set_timesteps(num_inference_steps=NUM_INFERENCE_STEPS)

for i in range(num_samples):
    noise = torch.randn((Z_shape)).to(device)  # adjust shape as needed
    synthetic_img = inferer.sample(
        input_noise=noise,
        autoencoder_model=autoencoder.module,
        diffusion_model=unet.module,
        scheduler=scheduler
    )

    # Convert to numpy and remove batch and channel dims if needed:
    img_np=synthetic_img.detach().cpu().squeeze().numpy()
    nifti_img = nib.Nifti1Image(img_np, affine=np.eye(4))
    nib.save(nifti_img,  os.path.join(output_path,f'synthetic_volume_{i}.nii.gz'))

#### -------------------------------------------------------------------------
#### -------------------------- Evaluate generated samples --------------------
#### -------------------------------------------------------------------------

# # Directories & config
# real_dir = r'/home/ma_farooq/Ayman/Data/all/unconditional_test/'
# gen_dir = output_path
# output_csv = os.path.join(output_path, "volume_metrics.csv")
# num_samples_to_evaluate = num_samples  # assumed defined

# # --- Models: create on correct device (no DDP wrapping for LPIPS/inception for inference) ---
# # LPIPS (construct then move to device)
# lpips_model = lpips.LPIPS(net='alex')  # construct on CPU
# lpips_model.to(device)
# lpips_model.eval()

# # Inception (used for activations). Keep eval() and no DDP wrap for inference.
# inception_model = inception_v3(pretrained=True, transform_input=False).to(device)
# inception_model.eval()
# # If you want intermediate features (recommended for FID), register forward hook in get_activations_for_vols.

# # sync
# dist.barrier()

# def load_nifti_preprocessed(path):
#     data = {"image": path}
#     data = train_transforms(data)
#     # Expect transform returns tensor with shape (H, W, D) or (C, H, W, D) depending on pipeline - adjust squeeze accordingly
#     return data["image"].squeeze().numpy()

# def load_nifti(path):
#     vol = nib.load(path).get_fdata().astype(np.float32)
#     vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)
#     return vol

# def compute_metrics(real_vol, gen_vol):
#     """Compute SSIM, PSNR, LPIPS across slices. Returns (ssim_mean, psnr_mean, lpips_mean)."""
#     assert real_vol.shape == gen_vol.shape, f"Shape mismatch: {real_vol.shape} vs {gen_vol.shape}"

#     ssim_vals, psnr_vals, lpips_vals = [], [], []

#     depth = real_vol.shape[2]
#     for z in range(depth):
#         real_slice = real_vol[:, :, z]
#         gen_slice = gen_vol[:, :, z]

#         # SSIM & PSNR (assumes data_range=1.0 because we normalized volumes)
#         try:
#             ssim_vals.append(ssim(real_slice, gen_slice, data_range=1.0))
#         except Exception:
#             ssim_vals.append(0.0)
#         try:
#             psnr_vals.append(psnr(real_slice, gen_slice, data_range=1.0))
#         except Exception:
#             psnr_vals.append(0.0)

#         # LPIPS expects [B, C, H, W] and 3 channels
#         real_t = torch.tensor(real_slice, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
#         gen_t = torch.tensor(gen_slice, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
#         real_lpips = real_t.repeat(1, 3, 1, 1)
#         gen_lpips = gen_t.repeat(1, 3, 1, 1)

#         with torch.no_grad():
#             lp = lpips_model(real_lpips, gen_lpips).item()
#         lpips_vals.append(lp)

#     # handle possible empty lists (defensive)
#     ssim_mean = float(np.mean(ssim_vals)) if len(ssim_vals) > 0 else 0.0
#     psnr_mean = float(np.mean(psnr_vals)) if len(psnr_vals) > 0 else 0.0
#     lpips_mean = float(np.mean(lpips_vals)) if len(lpips_vals) > 0 else 0.0

#     return ssim_mean, psnr_mean, lpips_mean
# def get_activations_for_vols(volumes, model=inception_model, device=device):
#     """
#     Extract activations (Inception features) from a list of 3D volumes.
#     Each volume: np.ndarray of shape (H, W, D) normalized to [0, 1].
#     We'll take middle slices and feed to InceptionV3 to approximate FID.
#     Returns a numpy array of shape (N_slices_total, feat_dim).
#     """
#     if len(volumes) == 0:
#         return np.zeros((0, 2048), dtype=np.float32)

#     feats = []
#     model.eval()
#     with torch.no_grad():
#         for vol in volumes:
#             H, W, D = vol.shape
#             mid_slices = [D // 4, D // 2, 3 * D // 4]  # sample 3 slices per volume for efficiency
#             for z in mid_slices:
#                 sl = vol[:, :, z]
#                 sl = np.clip(sl, 0, 1)
#                 t = torch.tensor(sl, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)  # [1,1,H,W]
#                 t = t.repeat(1, 3, 1, 1)  # [1,3,H,W]
#                 t = F.interpolate(t, size=(299, 299), mode='bilinear', align_corners=False)

#                 # Pass through InceptionV3 up to the penultimate layer
#                 out = model(t)
#                 if isinstance(out, tuple):  # sometimes returns (logits, aux)
#                     out = out[0]
#                 feats.append(out.squeeze().cpu().numpy())

#     feats = np.stack(feats, axis=0)
#     return feats
# def gather_activations(local_acts: np.ndarray):
#     """
#     Safe gather of activation arrays across ranks using dist.all_gather on tensors.
#     local_acts: np.ndarray with shape (N_local, feat_dim). If no local samples, pass an array of shape (0, feat_dim).
#     Returns concatenated numpy array of shape (N_total, feat_dim) on rank 0, else None.
#     """
#     world_size = dist.get_world_size()
#     rank = dist.get_rank()

#     # If local_acts is None -> treat as empty
#     if local_acts is None:
#         # We don't know feat_dim; communicate zero-shape sentinel
#         # Represent empties as shape (0, 0)
#         local_n = 0
#         feat_dim = 0
#     else:
#         local_acts = np.asarray(local_acts)
#         if local_acts.ndim == 1:
#             local_acts = local_acts.reshape(1, -1)
#         local_n = local_acts.shape[0]
#         feat_dim = local_acts.shape[1] if local_n > 0 else 0

#     # Each rank will share (n, feat_dim). Gather those first to determine feature dimension and sizes.
#     meta = torch.tensor([local_n, feat_dim], device=device, dtype=torch.long)
#     metas = [torch.zeros_like(meta) for _ in range(world_size)]
#     dist.all_gather(metas, meta)
#     metas = [m.cpu().numpy() for m in metas]  # list of [n, feat_dim]

#     sizes = [int(m[0]) for m in metas]
#     dims = [int(m[1]) for m in metas]
#     max_feat_dim = max(dims) if len(dims) > 0 else 0
#     max_n = max(sizes) if len(sizes) > 0 else 0

#     # If nobody has any activations, return None
#     if max_n == 0 or max_feat_dim == 0:
#         return None

#     # Prepare local tensor padded to (max_n, max_feat_dim)
#     if local_n == 0:
#         local_tensor = torch.zeros((max_n, max_feat_dim), dtype=torch.float32, device=device)
#     else:
#         t = torch.from_numpy(local_acts).float().to(device)
#         if t.shape[1] < max_feat_dim:
#             pad = torch.zeros((t.shape[0], max_feat_dim - t.shape[1]), dtype=t.dtype, device=device)
#             t = torch.cat([t, pad], dim=1)
#         if t.shape[0] < max_n:
#             pad2 = torch.zeros((max_n - t.shape[0], max_feat_dim), dtype=t.dtype, device=device)
#             t = torch.cat([t, pad2], dim=0)
#         # If t may be larger than (max_n,max_feat_dim) in some odd case, trim
#         local_tensor = t[:max_n, :max_feat_dim]

#     # Gather padded tensors from all ranks
#     gathered = [torch.zeros_like(local_tensor) for _ in range(world_size)]
#     dist.all_gather(gathered, local_tensor)

#     # Only rank 0 trims and concatenates
#     if rank == 0:
#         all_list = []
#         for i, (g, n_i, d_i) in enumerate(zip(gathered, sizes, dims)):
#             if n_i == 0:
#                 continue
#             # trim to original sizes
#             arr = g[:n_i, :d_i].cpu().numpy()
#             all_list.append(arr)
#         if len(all_list) == 0:
#             return None
#         return np.concatenate(all_list, axis=0)
#     else:
#         return None

# def compute_fid_from_acts(real_acts, gen_acts):
#     mu1, sigma1 = np.mean(real_acts, axis=0), np.cov(real_acts, rowvar=False)
#     mu2, sigma2 = np.mean(gen_acts, axis=0), np.cov(gen_acts, rowvar=False)
#     fid = np.sum((mu1 - mu2) ** 2) + np.trace(sigma1 + sigma2 - 2 * sqrtm(sigma1 @ sigma2))
#     return float(np.real(fid))

# def average_reduce_scalar(x):
#     t = torch.tensor([x], device=device, dtype=torch.float32)
#     dist.all_reduce(t, op=dist.ReduceOp.SUM)
#     t /= dist.get_world_size()
#     return float(t.item())

# # --- split files among ranks so each rank processes a subset ---
# all_real_files = sorted([f for f in os.listdir(real_dir) if f.endswith(".nii.gz")])[:num_samples_to_evaluate]
# all_gen_files = sorted([f for f in os.listdir(gen_dir) if f.endswith(".nii.gz")])[:num_samples_to_evaluate]
# assert len(all_real_files) == len(all_gen_files)

# local_real_files = all_real_files[rank::dist.get_world_size()]
# local_gen_files = all_gen_files[rank::dist.get_world_size()]

# records_local = []
# local_real_vols = []
# local_gen_vols = []

# for rf, gf in tqdm(zip(local_real_files, local_gen_files), total=len(local_real_files), desc=f"Rank {rank} eval"):
#     real_vol = load_nifti_preprocessed(os.path.join(real_dir, rf))
#     gen_vol = load_nifti(os.path.join(gen_dir, gf))

#     ssim_v, psnr_v, lpips_v = compute_metrics(real_vol, gen_vol)

#     # average_reduce across ranks so every rank has the averaged scalar
#     ssim_v_avg = average_reduce_scalar(ssim_v)
#     psnr_v_avg = average_reduce_scalar(psnr_v)
#     lpips_v_avg = average_reduce_scalar(lpips_v)

#     records_local.append({
#         "volume_name": rf,
#         "SSIM": ssim_v_avg,
#         "PSNR_dB": psnr_v_avg,
#         "LPIPS": lpips_v_avg,
#     })

#     local_real_vols.append(real_vol)
#     local_gen_vols.append(gen_vol)

# # --- Gather activations from all ranks so rank 0 can compute FID ---
# # get_activations_for_vols should return np.ndarray shape (N_local, feat_dim) or None/empty array if no local samples
# local_real_acts = get_activations_for_vols(local_real_vols)
# local_gen_acts = get_activations_for_vols(local_gen_vols)

# # Use safe tensor-based gather (not all_gather_object) for large arrays
# real_acts_full = gather_activations(local_real_acts)
# gen_acts_full = gather_activations(local_gen_acts)

# # Only rank 0 computes FID using full gathered activations
# fid_value = None
# if rank == 0 and real_acts_full is not None and gen_acts_full is not None:
#     fid_value = compute_fid_from_acts(real_acts_full, gen_acts_full)
#     print(f"\nFID score: {fid_value:.4f}")
# elif rank == 0:
#     print("\nFID not computed: missing activations on one or more ranks.")

# # --- Gather records to rank 0 for CSV writing ---
# # records_local is small; using all_gather_object is fine for these small python objects
# all_records = [None for _ in range(dist.get_world_size())]
# dist.all_gather_object(all_records, records_local)

# if rank == 0:
#     # flatten
#     all_records_flat = [r for sub in all_records for r in (sub if sub is not None else [])]
#     df = pd.DataFrame(all_records_flat)

#     # add mean row
#     df.loc[len(df)] = {
#         "volume_name": "MEAN",
#         "SSIM": df["SSIM"].mean(),
#         "PSNR_dB": df["PSNR_dB"].mean(),
#         "LPIPS": df["LPIPS"].mean(),
#     }

#     # add FID as a new row with a dedicated column
#     df_fid = {
#         "volume_name": "FID",
#         "SSIM": np.nan,
#         "PSNR_dB": np.nan,
#         "LPIPS": np.nan,
#     }
#     if fid_value is not None:
#         df_fid["FID"] = fid_value
#     df = df.append(df_fid, ignore_index=True)

#     df.to_csv(output_csv, index=False)
#     print(f"\nResults saved to: {output_csv}")
#     print(df.tail())

# # finish
# dist.barrier()
# dist.destroy_process_group()
# torch.cuda.empty_cache()
