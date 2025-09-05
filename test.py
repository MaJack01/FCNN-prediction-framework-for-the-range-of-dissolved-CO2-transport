import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# ======================

DATA_DIR = r"your file path"
TEST_CSV = os.path.join(DATA_DIR, "test.csv")
MODEL_B_PATH = os.path.join(DATA_DIR, "best_model.pth")
SCALER_B_X = os.path.join(DATA_DIR, "input_scaler.save")
SCALER_B_Y = os.path.join(DATA_DIR, "target_scaler.save")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================

class FCNN(nn.Module):
    def __init__(self, input_dim=6, output_dim=20):
        super().__init__()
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

def load_model_b(path_model, path_scaler_x, path_scaler_y):
    model = FCNN().to(device)
    model.load_state_dict(torch.load(path_model, map_location=device))
    model.eval()
    scaler_x = joblib.load(path_scaler_x)
    scaler_y = joblib.load(path_scaler_y)
    return model, scaler_x, scaler_y


# ======================
def predict():

    df = pd.read_csv(TEST_CSV)
    X_raw = df.iloc[:, :6].values.astype(np.float32)
    Y_true = df.iloc[:, 6:].values.astype(np.float32)


    mask = (Y_true != -1).astype(np.float32)


    model_b, scaler_bx, scaler_by = load_model_b(MODEL_B_PATH, SCALER_B_X, SCALER_B_Y)


    X_scaled = scaler_bx.transform(X_raw)
    X_t = torch.tensor(X_scaled).float().to(device)
    with torch.no_grad():
        y_pred_scaled = model_b(X_t).cpu().numpy()


    y_pred = scaler_by.inverse_transform(y_pred_scaled)


    y_pred_masked = y_pred.copy()
    y_pred_masked[mask == 0] = np.nan
    # ===================================================


    y_pred_eval = y_pred.copy()
    y_pred_eval[mask == 0] = np.nan
    y_true_eval = np.where(Y_true == -1, np.nan, Y_true)

    r2_list, rmse_list, nrmse_list = [], [], []
    for yt, yp in zip(y_true_eval, y_pred_eval):
        valid = (~np.isnan(yt)) & (~np.isnan(yp))
        if np.sum(valid) >= 2:
            r2 = r2_score(yt[valid], yp[valid])
            rmse = np.sqrt(mean_squared_error(yt[valid], yp[valid]))
            rng = np.max(yt[valid]) - np.min(yt[valid])
            nrmse = rmse / rng if rng > 0 else np.nan
        else:
            r2, rmse, nrmse = np.nan, np.nan, np.nan
        r2_list.append(r2)
        rmse_list.append(rmse)
        nrmse_list.append(nrmse)


    df_pred = pd.DataFrame(y_pred_masked, columns=[f"X{i+1}_pred" for i in range(20)])
    df_true = pd.DataFrame(y_true_eval, columns=[f"X{i+1}_true" for i in range(20)])
    df_metrics = pd.DataFrame({"R2": r2_list, "RMSE": rmse_list, "NRMSE": nrmse_list})
    out = pd.concat([df_pred, df_true, df_metrics], axis=1)

    out_path = os.path.join(DATA_DIR, "test_predictions.csv")
    out.to_csv(out_path, index=False)


if __name__ == "__main__":
    predict()
