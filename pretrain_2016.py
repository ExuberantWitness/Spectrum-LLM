"""
Self-supervised pre-training on RadioML2016 pkl data.
Adapted from pretrain.py which uses RadioML2018 HDF5.

Tasks:
1. Masked reconstruction: mask 30% of timesteps, reconstruct original signal
2. Next-slot prediction: predict last timestep value from preceding timesteps
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from Model.model import ConformerPretrain
from utils import create_lr_lambda, EarlyStopping, create_mask, masked_reconstruction_loss, add_noise
import pickle
from tqdm import tqdm
import argparse
import os


class PretrainDataset2016(Dataset):
    """Load RadioML2016 pkl, apply mask + noise for self-supervised pre-training."""

    def __init__(self, samples, noise_std=0.001, mask_ratio=0.3):
        """
        Args:
            samples: np.ndarray of shape (N, 128, 2) — already in AP format, normalized
            noise_std: Gaussian noise std for augmentation
            mask_ratio: Ratio of timesteps to mask
        """
        self.samples = torch.from_numpy(samples).float()
        self.noise_std = noise_std
        self.mask_ratio = mask_ratio

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]  # (128, 2)
        # Add noise + create mask (same as HDF5Dataset2)
        noise_data = add_noise(sample, self.noise_std)
        masked_data, mask, pre_labels = create_mask(noise_data, self.mask_ratio)
        return sample, masked_data, mask, pre_labels


def load_radioml2016(pkl_path):
    """Load RadioML2016 pkl and return all samples in (N, 128, 2) AP-normalized format."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    all_samples = []
    for key, value in data.items():
        # value shape: (num_samples, 2, 128) — IQ format
        # Transpose to (num_samples, 128, 2)
        value = np.transpose(value, (0, 2, 1))
        all_samples.append(value)

    all_samples = np.concatenate(all_samples, axis=0)  # (N, 128, 2)

    # Convert IQ to Amplitude-Phase (same as process_2018.py)
    I = all_samples[:, :, 0]
    Q = all_samples[:, :, 1]
    amplitude = np.sqrt(I**2 + Q**2)
    amplitude = np.log(amplitude)  # Natural log (matches amc.py iq2ap)
    phase = np.arctan2(Q, I)
    all_samples = np.stack((amplitude, phase), axis=-1)

    # Per-sample, per-channel min-max normalization (matches process_2018.py)
    normalized = np.zeros_like(all_samples)
    for i in range(all_samples.shape[0]):
        for ch in range(2):
            channel_data = all_samples[i, :, ch]
            min_val = channel_data.min()
            max_val = channel_data.max()
            if max_val - min_val > 1e-8:
                normalized[i, :, ch] = (channel_data - min_val) / (max_val - min_val)
            else:
                normalized[i, :, ch] = 0.0

    return normalized


def train_single_epoch(model, train_dataloader, optimizer, scheduler, device):
    model.train()
    train_loss = []

    iterator = tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc="Training")
    for idx, (data, masked_data, mask, pre_labels) in iterator:
        data = data.to(device)
        masked_data = masked_data.to(device)
        mask = mask.to(device)
        pre_labels = pre_labels.to(device)

        reconstructed_signal, predicted_signal = model(masked_data, mask)
        reconstructed_loss = masked_reconstruction_loss(data, reconstructed_signal, mask, reduction='mean')
        predicted_loss = F.mse_loss(predicted_signal, pre_labels)
        loss = reconstructed_loss + predicted_loss

        train_loss.append(loss.item())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        iterator.set_postfix({'loss': f'{loss.item():.6f}'})

    return train_loss


def validate(model, val_dataloader, device):
    model.eval()
    val_loss = []

    with torch.no_grad():
        for data, masked_data, mask, pre_labels in tqdm(val_dataloader, desc="Validation"):
            data = data.to(device)
            masked_data = masked_data.to(device)
            mask = mask.to(device)
            pre_labels = pre_labels.to(device)

            reconstructed_signal, predicted_signal = model(masked_data, mask)
            reconstructed_loss = masked_reconstruction_loss(data, reconstructed_signal, mask, reduction='mean')
            predicted_loss = F.mse_loss(predicted_signal, pre_labels)
            loss = reconstructed_loss + predicted_loss
            val_loss.append(loss.item())

    return val_loss


def main():
    parser = argparse.ArgumentParser(description="Pretrain SpectrumFM on RadioML2016")
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=4e-4)
    parser.add_argument('--warmup_steps', type=int, default=2000)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--noise_std', type=float, default=0.001)
    parser.add_argument('--mask_ratio', type=float, default=0.3)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--save_path', type=str, default='Checkpoint/pretrain_2016.pt')
    parser.add_argument('--data_path', type=str, default='Data/RML2016.10a_dict.pkl')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.local_rank}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load and preprocess data
    print("Loading RadioML2016 data...")
    all_samples = load_radioml2016(args.data_path)
    print(f"Total samples: {all_samples.shape[0]}, shape: {all_samples.shape}")

    # Train/val split
    N = all_samples.shape[0]
    indices = np.random.permutation(N)
    val_size = int(N * args.val_ratio)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    train_samples = all_samples[train_indices]
    val_samples = all_samples[val_indices]
    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}")

    train_dataset = PretrainDataset2016(train_samples, args.noise_std, args.mask_ratio)
    val_dataset = PretrainDataset2016(val_samples, args.noise_std, args.mask_ratio)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # Model
    model = ConformerPretrain(2, 256, 4, 16, 512, 1024).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params:,}")

    # Optimizer + scheduler
    total_steps = args.epochs * len(train_dataloader)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, create_lr_lambda(args.warmup_steps, total_steps))

    # Early stopping
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    early_stopping = EarlyStopping(patience=7, verbose=True, path=args.save_path, monitor='loss', pretrain=True)

    best_loss = float('inf')
    for epoch in range(args.epochs):
        train_loss = train_single_epoch(model, train_dataloader, optimizer, scheduler, device)
        avg_train_loss = np.mean(train_loss)
        print(f"Epoch [{epoch+1}/{args.epochs}], TrainLoss: {avg_train_loss:.7f}")

        # Validate
        val_loss = validate(model, val_dataloader, device)
        avg_val_loss = np.mean(val_loss)
        print(f"Epoch [{epoch+1}/{args.epochs}], ValLoss: {avg_val_loss:.7f}")

        early_stopping(avg_val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping")
            break

    # Save final encoder
    torch.save(model.encoder.state_dict(), args.save_path)
    print(f"Pre-trained encoder saved to {args.save_path}")


if __name__ == "__main__":
    main()
