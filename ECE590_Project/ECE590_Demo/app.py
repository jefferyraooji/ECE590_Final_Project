# app.py
# -*- coding: utf-8 -*-

import os
import warnings
import requests
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')  # Prevent trying to open a GUI window in server environments
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, request, jsonify, render_template, send_file
from io import BytesIO

from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------
# SUPPRESS SPECIFIC FUTUREWARNINGS ABOUT GRADSCALER & AUTOCAST
# --------------------------------------------------------------------------
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r"^`torch\.cuda\.amp\.GradScaler\(args\.\.\.\)` is deprecated"
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r"^`torch\.cuda\.amp\.autocast\(args\.\.\.\)` is deprecated"
)

from torch.cuda.amp import autocast, GradScaler

###############################################################################
# Global Constants
###############################################################################
TRAIN_URL  = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"
TEST_URL   = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt"
TRAIN_FILE = "KDDTrain+.txt"
TEST_FILE  = "KDDTest+.txt"
CSV_PATH   = "nsl_kdd.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = None
class_names = None
scaler = None
window_size = 10
numeric_cols = []
object_cols = []
label_encoder = None

# Flag to indicate whether the model has been trained or not
model_trained = False

###############################################################################
# Flask Initialization
###############################################################################
app = Flask(__name__)

###############################################################################
# Helper Functions: Download Files
###############################################################################
def download_file(url, filename):
    """Download the file if it does not exist locally."""
    if os.path.exists(filename):
        print(f"{filename} already exists, skipping download.")
        return
    print(f"Downloading {filename} ...")
    r = requests.get(url)
    if r.status_code == 200:
        with open(filename, "wb") as f:
            f.write(r.content)
        print(f"Download completed: {filename}")
    else:
        raise RuntimeError(f"Failed to download {filename}, status code: {r.status_code}")

###############################################################################
# Helper Functions: Prepare NSL-KDD CSV
###############################################################################
def prepare_nsl_kdd_data():
    column_names = [
        "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
        "wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
        "root_shell","su_attempted","num_root","num_file_creations","num_shells","num_access_files",
        "num_outbound_cmds","is_host_login","is_guest_login","count","srv_count","serror_rate",
        "srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
        "srv_diff_host_rate","dst_host_count","dst_host_srv_count","dst_host_same_srv_rate",
        "dst_host_diff_srv_rate","dst_host_same_src_port_rate","dst_host_srv_diff_host_rate",
        "dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
        "label"
    ]

    # Download files if they do not exist
    download_file(TRAIN_URL, TRAIN_FILE)
    download_file(TEST_URL, TEST_FILE)

    train_df = pd.read_csv(TRAIN_FILE, names=column_names)
    test_df  = pd.read_csv(TEST_FILE,  names=column_names)
    merged_df = pd.concat([train_df, test_df], ignore_index=True)

    merged_df.to_csv(CSV_PATH, index=False)
    print(f"Generated {CSV_PATH}")

###############################################################################
# Sliding Window Sequence
###############################################################################
def create_sequences(X_data, y_data, window=10):
    seq_X, seq_y = [], []
    for i in range(len(X_data) - window + 1):
        seq_X.append(X_data[i:i+window])
        seq_y.append(y_data[i+window-1])
    return np.array(seq_X), np.array(seq_y)

###############################################################################
# Transformer Model
###############################################################################
class SimpleTransformer(nn.Module):
    def __init__(self, input_dim, num_classes, seq_len=10, d_model=64, nhead=4, 
                 num_layers=2, dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.input_fc = nn.Linear(input_dim, d_model)
        
        # Positional Encoding (fixed)
        pos_enc = torch.zeros(seq_len, d_model)
        positions = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-np.log(10000.0) / d_model))
        pos_enc[:, 0::2] = torch.sin(positions * div_term)
        pos_enc[:, 1::2] = torch.cos(positions * div_term)
        pos_enc = pos_enc.unsqueeze(0)  # shape: (1, seq_len, d_model)
        self.register_buffer('pos_enc', pos_enc)

        self.num_layers = num_layers
        self.attn_layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        self.ff1_layers = nn.ModuleList([nn.Linear(d_model, dim_feedforward) for _ in range(num_layers)])
        self.ff2_layers = nn.ModuleList([nn.Linear(dim_feedforward, d_model) for _ in range(num_layers)])
        self.norm1_layers = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.norm2_layers = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.output_fc = nn.Linear(d_model, num_classes)

    def forward(self, x, return_attn=False):
        batch_size, seq_len, _ = x.shape
        out = self.input_fc(x)
        # Add positional encoding
        out = out + self.pos_enc[:, :seq_len, :]

        final_attn = None
        for i in range(self.num_layers):
            if return_attn and (i == self.num_layers - 1):
                attn_out, attn_weights = self.attn_layers[i](out, out, out, need_weights=True)
                final_attn = attn_weights
            else:
                attn_out, _ = self.attn_layers[i](out, out, out, need_weights=False)

            out = self.norm1_layers[i](out + self.dropout(attn_out))

            ff_out = torch.relu(self.ff1_layers[i](out))
            ff_out = self.ff2_layers[i](ff_out)
            out = self.norm2_layers[i](out + self.dropout(ff_out))

        last_rep = out[:, -1, :]  # shape: (batch_size, d_model)
        logits = self.output_fc(last_rep)
        if return_attn:
            return logits, final_attn
        else:
            return logits

###############################################################################
# Evaluation Helper
###############################################################################
def evaluate_model(model, loader, criterion=None):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0

    with torch.no_grad():
        for Xb, Yb in loader:
            Xb, Yb = Xb.to(device), Yb.to(device)
            with autocast(enabled=(device.type == "cuda")):
                logits = model(Xb)
                if criterion is not None:
                    loss = criterion(logits, Yb)
                    total_loss += loss.item() * Xb.size(0)

            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(Yb.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)

    avg_loss = total_loss / len(loader.dataset) if criterion is not None else None

    return acc, prec, rec, avg_loss

###############################################################################
# Train NSL-KDD Model
###############################################################################
def train_nslkdd_model(epochs=10):
    global model, class_names, scaler, numeric_cols, object_cols
    global label_encoder, model_trained

    # If CSV does not exist, prepare the data
    if not os.path.exists(CSV_PATH):
        prepare_nsl_kdd_data()

    df = pd.read_csv(CSV_PATH)

    # Basic missing value handling
    if df.isnull().values.any():
        df = df.fillna(method='ffill').fillna(method='bfill')

    label_col = "label"
    y_raw = df[label_col].copy()
    X_df = df.drop(columns=[label_col])

    # Identify object columns and label-encode them
    object_cols = X_df.select_dtypes(include=["object"]).columns.tolist()
    for col in object_cols:
        le_col = LabelEncoder()
        X_df[col] = le_col.fit_transform(X_df[col])

    # Label-encode the target
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = label_encoder.classes_

    # Numeric columns
    numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()

    # Scale numeric features
    scaler = StandardScaler()
    X_df[numeric_cols] = scaler.fit_transform(X_df[numeric_cols])

    X = X_df.values

    # Train/Val/Test split
    X_train_all, X_temp, y_train_all, y_temp = train_test_split(
        X, y, test_size=0.3, shuffle=True, random_state=42
    )
    val_ratio = 0.3333
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=(1 - val_ratio), shuffle=True, random_state=42
    )

    # Create sliding-window sequences
    X_train_seq, y_train_seq = create_sequences(X_train_all, y_train_all, window_size)
    X_val_seq,   y_val_seq   = create_sequences(X_val,       y_val,       window_size)
    X_test_seq,  y_test_seq  = create_sequences(X_test,      y_test,      window_size)

    # Convert to torch.Tensor
    X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_seq, dtype=torch.long)
    X_val_t   = torch.tensor(X_val_seq,   dtype=torch.float32)
    y_val_t   = torch.tensor(y_val_seq,   dtype=torch.long)
    X_test_t  = torch.tensor(X_test_seq,  dtype=torch.float32)
    y_test_t  = torch.tensor(y_test_seq,  dtype=torch.long)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    val_dataset   = TensorDataset(X_val_t,   y_val_t)
    test_dataset  = TensorDataset(X_test_t,  y_test_t)

    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Build model
    input_dim = X_train_seq.shape[2]
    num_classes = len(class_names)

    model = SimpleTransformer(
        input_dim=input_dim,
        num_classes=num_classes,
        seq_len=window_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.1
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scaler_amp = GradScaler(enabled=(device.type == "cuda"))

    # For plotting
    train_losses = []
    val_accs = []

    # Training loop
    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0

        for Xb, Yb in train_loader:
            Xb, Yb = Xb.to(device), Yb.to(device)
            optimizer.zero_grad()

            with autocast(enabled=(device.type == "cuda")):
                logits = model(Xb)
                loss = criterion(logits, Yb)

            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()

            running_loss += loss.item() * Xb.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        acc_val, prec_val, rec_val, val_loss = evaluate_model(model, val_loader, criterion)
        train_losses.append(epoch_loss)
        val_accs.append(acc_val)

        print(f"Epoch {epoch}/{epochs} | Loss: {epoch_loss:.4f} | ValAcc: {acc_val:.4f} | ValPrec: {prec_val:.4f} | ValRec: {rec_val:.4f}")

    # Final test metrics
    test_acc, test_prec, test_rec, test_loss = evaluate_model(model, test_loader, criterion)
    print(f"\n[Final Test] Accuracy={test_acc:.4f}, MacroPrecision={test_prec:.4f}, MacroRecall={test_rec:.4f}")

    # Mark that model is trained
    global model_trained
    model_trained = True

    # Plot training curves
    epochs_range = range(1, epochs+1)
    plt.figure(figsize=(10,4))

    plt.subplot(1,2,1)
    plt.plot(epochs_range, train_losses, marker='o', label='Train Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Transformer Training Loss")
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(epochs_range, val_accs, marker='o', label='Validation Accuracy')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig("train_curves.png")
    plt.close()

    # Plot confusion matrix
    model.eval()
    all_preds = []
    all_labels = []
    for Xb, Yb in test_loader:
        Xb, Yb = Xb.to(device), Yb.to(device)
        with torch.no_grad():
            logits = model(Xb)
        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(Yb.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix (Test Set) - Transformer")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("confusion_matrix.png")
    plt.close()

    return {
        "test_accuracy": test_acc,
        "test_precision": test_prec,
        "test_recall": test_rec
    }

###############################################################################
# Flask Routes
###############################################################################
@app.route("/")
def index():
    """Index page: a simple HTML with links to training curves or confusion matrix."""
    return render_template("index.html", model_ready=model_trained)

@app.route("/train", methods=["GET"])
def train_route():
    """
    GET /train
    Manually trigger training (or you could call it automatically on startup if you want).
    By default, it trains for 10 epochs. You can override by adding ?epochs=5 in the URL.
    E.g.: /train?epochs=5
    """
    try:
        epochs = int(request.args.get("epochs", 10))
        result = train_nslkdd_model(epochs=epochs)
        return jsonify({
            "status": "success",
            "detail": f"Model training completed (epochs={epochs})",
            "test_acc": result["test_accuracy"],
            "test_precision": result["test_precision"],
            "test_recall": result["test_recall"]
        })
    except Exception as e:
        return jsonify({"status": "error", "detail": str(e)}), 500

@app.route("/predict", methods=["POST"])
def predict_route():
    """
    POST /predict
    Accepts JSON input:
    {
      "samples": [
         [ [feature1], [feature2], ..., [feature10] ],
         ...
      ]
    }
    shape: (batch_size, window_size=10, feature_dim)
    Returns the predicted class labels as strings.
    """
    global model, scaler, label_encoder, model_trained
    if not model_trained:
        return jsonify({"status": "error", "detail": "Model is not trained yet, please call /train first."}), 400

    data = request.get_json()
    if not data or "samples" not in data:
        return jsonify({"status": "error", "detail": "JSON input must contain 'samples'."}), 400

    # Parse input
    samples = data["samples"]  # expected shape: (batch_size, window_size, feature_dim)
    samples = np.array(samples)

    if samples.ndim == 2:
        # Only one sequence provided (shape: (window_size, feature_dim)), expand dims
        samples = np.expand_dims(samples, axis=0)

    # Scale numeric features (assuming the same order of features as training)
    ns, sw, nf = samples.shape
    flat_samples = samples.reshape(ns * sw, nf).astype(np.float32)
    flat_samples_scaled = scaler.transform(flat_samples)
    samples_scaled = flat_samples_scaled.reshape(ns, sw, nf)

    X_tensor = torch.tensor(samples_scaled, dtype=torch.float32).to(device)

    # Inference
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    pred_labels = label_encoder.inverse_transform(preds)

    return jsonify({
        "status": "success",
        "predictions": pred_labels.tolist()
    })

@app.route("/train_curves", methods=["GET"])
def get_train_curves():
    """Returns the 'train_curves.png' plot if it exists."""
    if not os.path.exists("train_curves.png"):
        return jsonify({"status": "error", "detail": "train_curves.png does not exist. Please train first."}), 400
    return send_file("train_curves.png", mimetype='image/png')

@app.route("/confusion_matrix", methods=["GET"])
def get_confusion_matrix():
    """Returns the 'confusion_matrix.png' plot if it exists."""
    if not os.path.exists("confusion_matrix.png"):
        return jsonify({"status": "error", "detail": "confusion_matrix.png does not exist. Please train first."}), 400
    return send_file("confusion_matrix.png", mimetype='image/png')


###############################################################################
# Main Entry
###############################################################################
if __name__ == "__main__":
    # If you want to train on startup, you can uncomment this line:
    train_nslkdd_model(epochs=10)

    # Use host="0.0.0.0" to allow external (LAN) access; 
    # or "127.0.0.1" if you only need local machine access
    app.run(host="0.0.0.0", port=5000, debug=False)

