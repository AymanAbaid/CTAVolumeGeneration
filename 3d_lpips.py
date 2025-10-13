import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import resnet10, resnet18, resnet34
import random, os
from monai.transforms import (
    LoadImaged, EnsureChannelFirstd, ScaleIntensityRanged, ToTensord, Compose,ResizeWithPadOrCropd
)
from monai.data import Dataset, DataLoader
# Since LPIPS on 3D volume is computationally expensive we need to think of ways how we can make them memory efficient: Resizing, Cropping (patch-based LPIPS  is computed per patch ans then averages acoss patches), 
# Here we first resize it to decent size and then divide volume into patches to calculate lpips and we average it across all patches
class LPIPS3D(nn.Module):
    def __init__(self, backbone='resnet18', pretrained=True):
        super().__init__()
        if backbone == 'resnet18':
            self.net = resnet18(
            spatial_dims=3,
            n_input_channels=1,   # must be 1
            pretrained=True,      # load MedicalNet weights
            feed_forward=False,   # required for pretrained
            shortcut_type='A',    # required for pretrained
            bias_downsample=True  # required for pretrained
        )
        else:
            raise ValueError("Only resnet18 with pretrained MedicalNet weights is supported in this example")

        # Intermediate layers for LPIPS computation
        self.layers = nn.ModuleList([
            self.net.layer1,
            self.net.layer2,
            self.net.layer3,
            self.net.layer4
        ])
        self.weights = nn.Parameter(torch.ones(len(self.layers)))

    def extract_features(self, x):
        # Follow MedicalNet / MONAI ResNet forward
        # x -> conv1 -> norm1 -> relu -> maxpool -> layer1 -> layer2 ...
        x = self.net.conv1(x)
        x = self.net.bn1(x)
        x = self.net.act(x)
        x = self.net.maxpool(x)

        feats = []
        for layer in [self.net.layer1, self.net.layer2, self.net.layer3, self.net.layer4]:
            x = layer(x)
            feats.append(F.normalize(x, dim=1))
        return feats

    def forward(self, vol1, vol2):
        feats1 = self.extract_features(vol1)
        feats2 = self.extract_features(vol2)

        loss = 0
        for w, f1, f2 in zip(self.weights, feats1, feats2):
            loss += w * ((f1 - f2) ** 2).mean()
        return loss


def lpips3d_patchwise(model, vol1, vol2, patch_size=(64,64,64), stride=(32,32,32)):
    D, H, W = vol1.shape[2:]
    loss_sum, n = 0, 0

    for d in range(0, D - patch_size[0] + 1, stride[0]):
        for h in range(0, H - patch_size[1] + 1, stride[1]):
            for w in range(0, W - patch_size[2] + 1, stride[2]):
                patch1 = vol1[..., d:d+patch_size[0], h:h+patch_size[1], w:w+patch_size[2]]
                patch2 = vol2[..., d:d+patch_size[0], h:h+patch_size[1], w:w+patch_size[2]]
                loss_sum += model(patch1, patch2)
                n += 1
    return loss_sum / n

device = 'cuda:2' if torch.cuda.is_available() else 'cpu'
lpips3d = LPIPS3D(backbone='resnet18', pretrained=True).to(device)

# Compose MONAI transforms
transforms = Compose([
    LoadImaged(keys=["image"]),  # load .nii.gz
    EnsureChannelFirstd(keys=["image"]),  # ensure channel dimension
    ScaleIntensityRanged(keys=["image"], a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True),
    ResizeWithPadOrCropd(keys=["image"], spatial_size=(128,128,64)),  # optional, resample to manageable size
    ToTensord(keys=["image"]),  # convert to torch tensor
])

# Directories
dir_real = r"/home/ma_farooq/Ayman/Data/all/unconditional_test/"
dir_synth = r"/home/ma_farooq/Ayman/VolumeGeneration/output/run128_1/"

n_samples = 50  # number of samples to select from each directory

# Get NIfTI files
files_real = [os.path.join(dir_real, f) for f in os.listdir(dir_real) if f.endswith(".nii.gz")]
files_synth = [os.path.join(dir_synth, f) for f in os.listdir(dir_synth) if f.endswith(".nii.gz")]

# Randomly select n_samples
files_real = random.sample(files_real, min(n_samples, len(files_real)))
files_synth = random.sample(files_synth, min(n_samples, len(files_synth)))

# Create dataset dicts for MONAI
data_dicts_real = [{"image": f} for f in files_real]
data_dicts_synth = [{"image": f} for f in files_synth]

# Create datasets and loaders
dataset_real = Dataset(data=data_dicts_real, transform=transforms)
dataset_synth = Dataset(data=data_dicts_synth, transform=transforms)

loader_real = DataLoader(dataset_real, batch_size=1, shuffle=False)
loader_synth = DataLoader(dataset_synth, batch_size=1, shuffle=False)

device = 'cuda:2' if torch.cuda.is_available() else 'cpu'

# Load volumes
vols_real = [batch["image"].to(device) for batch in loader_real]
vols_synth = [batch["image"].to(device) for batch in loader_synth]


# Compute LPIPS per pair and average
i=0
lpips_scores = []
for v_real, v_synth in zip(vols_real, vols_synth):
    score = lpips3d_patchwise(lpips3d, v_real, v_synth)
    print(f"Pair {i+1}: LPIPS3D similarity = {score.item()}")
    lpips_scores.append(score.item())
    i=i+1

# Average LPIPS across dataset
avg_lpips = sum(lpips_scores) / len(lpips_scores)
print(f"Average paired 3D LPIPS across dataset: {avg_lpips:.4f}")

# # Example paths
# data_dicts = [
#     {"image": r"/home/ma_farooq/Ayman/Data/all/unconditional_train/5_image.nii.gz"},
#     {"image": r"/home/ma_farooq/Ayman/VolumeGeneration/output/synthetic_volume_1.nii.gz"}
# ]

# # Create dataset (remove the trailing comma!)
# dataset = Dataset(data=data_dicts, transform=transforms)

# # DataLoader
# loader = DataLoader(dataset, batch_size=1, shuffle=False)

# 

# volumes = []
# for batch in loader:
#     vol = batch["image"].to(device)  # shape [B, C, D, H, W]
#     volumes.append(vol)

# vol1, vol2 = volumes[0], volumes[1]
# print("Volume shapes:", vol1.shape, vol2.shape)


# # # Example 3D volumes (e.g., MRI scans normalized to [0,1])
# # vol1 = torch.rand(1, 1, 64, 128, 128).to(device)
# # vol2 = torch.rand(1, 1, 64, 128, 128).to(device)

# score = lpips3d_patchwise(lpips3d, vol1, vol2, patch_size=(64,64,64), stride=(32,32,32))
# print("3D LPIPS similarity:", score.item())
