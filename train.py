import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import joblib
import shutil


# ======================
DATA_DIR = r"your file path"
DATA_FILE = os.path.join(DATA_DIR, "train.csv")
OUTPUT_DIR = os.path.join(DATA_DIR, "kfold_models")
BEST_MODEL_DIR = os.path.join(DATA_DIR, "best_model")
K = 5
EPOCHS = 200
BATCH_SIZE = 32

# ======================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================

class CO2Dataset(Dataset):
    def __init__(self, data, input_scaler=None, target_scaler=None, is_train=True):
        self.X = data[:, :6].astype(np.float32)
        self.Y = data[:, 6:].astype(np.float32)
        self.mask = (self.Y != -1).astype(np.float32)
        if is_train:
            self.input_scaler = StandardScaler()
            self.target_scaler = StandardScaler()
            self.X = self.input_scaler.fit_transform(self.X)
            self.Y = self.target_scaler.fit_transform(self.Y)
        else:
            self.input_scaler = input_scaler
            self.target_scaler = target_scaler
            self.X = self.input_scaler.transform(self.X)
            self.Y = self.target_scaler.transform(self.Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.Y[idx]), torch.tensor(self.mask[idx])

# ======================

class FCNN(nn.Module):
    def __init__(self, input_dim=6, output_dim=20):
        super(FCNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )

    def forward(self, x):
        return self.net(x)

# ======================

def huber_loss(pred, target, mask, delta=1.0):
    diff = pred - target
    abs_diff = torch.abs(diff)
    loss = torch.where(abs_diff < delta, 0.5 * diff ** 2, delta * (abs_diff - 0.5 * delta))
    loss = loss * mask
    valid = mask.sum()
    if valid == 0:
        return torch.tensor(0.0, requires_grad=True, device=pred.device)
    return loss.sum() / valid

# ======================

def train_one_fold(fold, train_data, val_data):
    fold_dir = os.path.join(OUTPUT_DIR, f"fold_{fold}")
    os.makedirs(fold_dir, exist_ok=True)

    train_dataset = CO2Dataset(train_data)
    val_dataset = CO2Dataset(val_data, input_scaler=train_dataset.input_scaler, target_scaler=train_dataset.target_scaler, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = FCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    best_r2_count = -1

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y, mask in train_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            optimizer.zero_grad()
            output = model(x)
            loss = huber_loss(output, y, mask)
            loss.backward()
            optimizer.step()

        model.eval()
        all_preds, all_targets, all_masks = [], [], []
        with torch.no_grad():
            for x, y, mask in val_loader:
                x, y, mask = x.to(device), y.to(device), mask.to(device)
                output = model(x)
                all_preds.append(output.cpu().numpy())
                all_targets.append(y.cpu().numpy())
                all_masks.append(mask.cpu().numpy())

        all_preds = np.vstack(all_preds)
        all_targets = np.vstack(all_targets)
        all_masks = np.vstack(all_masks)

        preds_inv = train_dataset.target_scaler.inverse_transform(all_preds)
        targets_inv = train_dataset.target_scaler.inverse_transform(all_targets)

        sample_r2_list = []
        for i in range(preds_inv.shape[0]):
            mask_i = all_masks[i] == 1
            if mask_i.sum() == 0:
                continue
            r2 = r2_score(targets_inv[i][mask_i], preds_inv[i][mask_i])
            sample_r2_list.append(r2)

        r2_above_90_count = sum(r2 > 0.9 for r2 in sample_r2_list)

        scheduler.step()

        print(f"Fold {fold} | Epoch {epoch}: R²>0.9 sample size = {r2_above_90_count}")

        if r2_above_90_count > best_r2_count:
            best_r2_count = r2_above_90_count
            torch.save(model.state_dict(), os.path.join(fold_dir, "best_model.pth"))
            joblib.dump(train_dataset.input_scaler, os.path.join(fold_dir, "input_scaler.save"))
            joblib.dump(train_dataset.target_scaler, os.path.join(fold_dir, "target_scaler.save"))
            print(f"  ✅ Fold {fold}: Best model saved with R²>0.9 sample size = {r2_above_90_count}")

    return best_r2_count

# ======================

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = pd.read_csv(DATA_FILE).values
    kf = KFold(n_splits=K, shuffle=True, random_state=42)

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(data), 1):
        train_data = data[train_idx]
        val_data = data[val_idx]
        best_count = train_one_fold(fold, train_data, val_data)
        fold_results.append(best_count)

    result_df = pd.DataFrame({
        'Fold': list(range(1, K+1)),
        'R2_above_0.9_Count': fold_results
    })
    result_df.to_csv(os.path.join(OUTPUT_DIR, "kfold_summary_results.csv"), index=False)

    best_fold = np.argmax(fold_results) + 1
    print()
    for i, count in enumerate(fold_results, 1):
        print(f"Fold {i}: R²>0.9 sample size = {count}")
    print(f"average R²>0.9 sample size: {np.mean(fold_results):.2f}")
    print(f" Recommended for use Fold {best_fold} ，R²>0.9 The highest sample size：{fold_results[best_fold-1]}")


    os.makedirs(BEST_MODEL_DIR, exist_ok=True)
    src_dir = os.path.join(OUTPUT_DIR, f"fold_{best_fold}")
    shutil.copy(os.path.join(src_dir, "best_model.pth"), os.path.join(BEST_MODEL_DIR, "best_model.pth"))
    shutil.copy(os.path.join(src_dir, "input_scaler.save"), os.path.join(BEST_MODEL_DIR, "input_scaler.save"))
    shutil.copy(os.path.join(src_dir, "target_scaler.save"), os.path.join(BEST_MODEL_DIR, "target_scaler.save"))

    print(f" The best invalid sample model and standard have been copied to {BEST_MODEL_DIR}")
