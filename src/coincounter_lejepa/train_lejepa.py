from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import lejepa


class MultiCropTransform:
    """2 globální pohledy (224x224) + 6 lokálních pohledů (98x98)."""
    def __init__(self, n_local: int = 6):
        color_jitter = transforms.ColorJitter(0.2, 0.2, 0.2, 0.05)
        norm = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )

        self.global_tf = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.3, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([color_jitter], p=0.5),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=5)], p=0.5),
            transforms.RandomSolarize(threshold=128, p=0.2),
            transforms.ToTensor(),
            norm,
        ])

        self.local_tf = transforms.Compose([
            transforms.RandomResizedCrop(98, scale=(0.05, 0.3)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([color_jitter], p=0.5),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.5),
            transforms.ToTensor(),
            norm,
        ])
        self.n_local = n_local

    def __call__(self, img):
        global_views = [self.global_tf(img) for _ in range(2)]
        local_views = [self.local_tf(img) for _ in range(self.n_local)]
        return global_views, local_views


class UnlabeledCoinsDataset(Dataset):
    def __init__(self, root_dir: str, transform=None):
        self.paths = [
            p for p in Path(root_dir).rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img) if self.transform else img


class LeJEPAEncoder(nn.Module):
    def __init__(self, proj_dim: int = 128):
        super().__init__()
        backbone = models.resnet18(weights=None)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.projector = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Linear(512, proj_dim),
        )

    def forward(self, x):
        feats = self.backbone(x)
        return self.projector(feats)


def train_lejepa():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Zařízení: {device} | bfloat16: {use_bf16}")

    # Hyperparametry
    epochs = 50
    batch_size = 64 if device.type == "cuda" else 16
    lr = 5e-4
    lamb = 0.05  # váha SIGReg vs. invariance loss

    dataset = UnlabeledCoinsDataset("./coins-cropped/train", transform=MultiCropTransform(n_local=6))
    print(f"Načteno {len(dataset)} výřezů mincí")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    model = LeJEPAEncoder(proj_dim=128).to(device)
    univariate_test = lejepa.univariate.EppsPulley(n_points=17)
    sigreg_fn = lejepa.multivariate.SlicingUnivariateTest(
        univariate_test=univariate_test,
        num_slices=1024,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr / 1000
    )

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for global_views, local_views in loader:
            global_views = [v.to(device, non_blocking=True) for v in global_views]
            local_views = [v.to(device, non_blocking=True) for v in local_views]

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                # Globální a lokální projekce
                g_emb = torch.stack([model(v) for v in global_views])   # [2, B, D]
                l_emb = torch.stack([model(v) for v in local_views])    # [6, B, D]
                all_emb = torch.cat([g_emb, l_emb], dim=0)              # [V, B, D]

                # Invariance loss: všechny pohledy k průměru globálních pohledů
                center = g_emb.mean(dim=0, keepdim=True)                # [1, B, D]
                inv_loss = (center - all_emb).square().mean()

                # SIGReg loss: isotropní Gaussovo rozdělení přes náhodné projekce
                sigreg_loss = sigreg_fn(all_emb.reshape(-1, all_emb.shape[-1]))

                loss = (1.0 - lamb) * inv_loss + lamb * sigreg_loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch:03d}/{epochs} | loss: {avg_loss:.4f} | lr: {scheduler.get_last_lr()[0]:.6f}")

    torch.save(model.backbone.state_dict(), "lejepa_coins_backbone.pt")
    print("Hotovo! Uloženo do lejepa_coins_backbone.pt")