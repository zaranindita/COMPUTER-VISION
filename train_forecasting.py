
import os, cv2, numpy as np, warnings
warnings.filterwarnings("ignore")
import mediapipe as mp

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import classification_report


DATA_ROOT = "dataset_split"
SEQ_LEN   = 8                 
BATCH     = 16
EPOCHS    = 15
LR        = 1e-4
LAMBDA_FORECAST = 1.0        
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 0               

# pose
mp_pose = mp.solutions.pose
_pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

def extract_keypoints(image_bgr):
    """Return (99,) = 33 joints * (x,y,z). Jika gagal: zeros."""
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    res = _pose.process(img_rgb)
    if res.pose_landmarks:
        kp = np.array([[lm.x, lm.y, lm.z] for lm in res.pose_landmarks.landmark], dtype=np.float32)
        return kp.reshape(-1)   # (99,)
    return np.zeros(33*3, dtype=np.float32)

# dataset
class FramesSequenceDataset(Dataset):
    """
    Membuat sequence sliding-window dari folder:
      root/{fall,non-fall}/*.jpg
    Mengembalikan:
      imgs_tensor: (T, 3, H, W)
      kps_tensor : (T, 99)  -> GT keypoints tiap frame
      label      : 0/1
    """
    def __init__(self, root_dir, seq_len=8, image_size=224):
        super().__init__()
        self.seq_len = seq_len
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

        classes = ["non-fall", "fall"]
        self.samples = []
        for ci, cname in enumerate(classes):
            cdir = os.path.join(root_dir, cname)
            if not os.path.isdir(cdir): 
                continue
            
            fnames = sorted([f for f in os.listdir(cdir) if f.lower().endswith((".jpg",".jpeg",".png"))])
            
            for i in range(0, max(0, len(fnames) - seq_len + 1)):
                seq = [os.path.join(cdir, fn) for fn in fnames[i:i+seq_len]]
                self.samples.append((seq, ci))
        if len(self.samples) == 0:
            raise RuntimeError(f"Tidak ada sequence di {root_dir}. Pastikan ada JPG & SEQ_LEN <= jumlah frame.")

        # cache folder keypoints
        self.cache_dir = os.path.join(root_dir, "_kp_cache")
        os.makedirs(self.cache_dir, exist_ok=True)

    def _kp_cache_path(self, img_path):
        base = img_path.replace(os.sep, "_").replace(":", "")
        return os.path.join(self.cache_dir, base + ".npy")

    def _load_img_and_kp(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            
            img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

        # keypoint cache
        cache_p = self._kp_cache_path(img_path)
        if os.path.exists(cache_p):
            kp = np.load(cache_p).astype(np.float32)
        else:
            kp = extract_keypoints(img)    
            np.save(cache_p, kp)

        img_t = self.transform(img)         
        return img_t, torch.from_numpy(kp)

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        paths, label = self.samples[idx]
        imgs, kps = [], []
        for p in paths:
            im, kp = self._load_img_and_kp(p)
            imgs.append(im); kps.append(kp)
        imgs = torch.stack(imgs, dim=0)    
        kps  = torch.stack(kps,  dim=0)     
        return imgs, kps, torch.tensor(label, dtype=torch.long)

#  Model  
class CNNLSTM_MultiTask(nn.Module):
    def __init__(self, feature_dim=512, lstm_hidden=256, num_layers=1, num_classes=2, forecast_dim=99):
        super().__init__()
       
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        modules = list(resnet.children())[:-1]   
        self.cnn = nn.Sequential(*modules)
        self.feature_dim = 512

        # lstm atas deret fitur
        self.lstm = nn.LSTM(input_size=self.feature_dim,
                            hidden_size=lstm_hidden,
                            num_layers=num_layers,
                            batch_first=True)

        # heads
        self.class_head    = nn.Linear(lstm_hidden, num_classes)
        self.forecast_head = nn.Linear(lstm_hidden, forecast_dim)

    def encode_frames(self, x):
        
        B,T,C,H,W = x.shape
        x = x.view(B*T, C, H, W)
        with torch.no_grad():               
            f = self.cnn(x).squeeze(-1).squeeze(-1)  
        f = f.view(B, T, self.feature_dim)
        return f

    def forward(self, images):
        
        seq_feats = self.encode_frames(images)            
        _, (h_n, _) = self.lstm(seq_feats)                
        h = h_n[-1]                                       
        logits   = self.class_head(h)                     
        forecast = self.forecast_head(h)                 
        return logits, forecast

# metriks
def mpjpe(pred, gt):             
    pred = pred.view(pred.size(0), -1, 3)   
    gt   = gt.view(gt.size(0),   -1, 3)
    return torch.mean(torch.norm(pred - gt, dim=2)).item()

def mpjve(seq_gt, pred_last):
    """
    seq_gt: (B,T,99) ground-truth keypoints
    pred_last: (B,99) prediksi keypoint frame T (1 step)
    MPJVE = beda kecepatan satu langkah terakhir.
    """
    prev = seq_gt[:, -2, :].view(seq_gt.size(0), -1, 3)   
    last = seq_gt[:, -1, :].view(seq_gt.size(0), -1, 3)
    pred = pred_last.view(pred_last.size(0), -1, 3)

    vel_gt   = last - prev
    vel_pred = pred - prev
    return torch.mean(torch.norm(vel_pred - vel_gt, dim=2)).item()

# train
def make_loaders(root=DATA_ROOT, seq_len=SEQ_LEN, batch=BATCH):
    train_ds = FramesSequenceDataset(os.path.join(root, "train"), seq_len, IMAGE_SIZE)
    val_ds   = FramesSequenceDataset(os.path.join(root, "val"),   seq_len, IMAGE_SIZE)
    test_ds  = FramesSequenceDataset(os.path.join(root, "test"),  seq_len, IMAGE_SIZE)

    train_ld = DataLoader(train_ds, batch_size=batch, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
    val_ld   = DataLoader(val_ds,   batch_size=batch, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    test_ld  = DataLoader(test_ds,  batch_size=batch, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    return train_ld, val_ld, test_ld

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

def train():
    train_ld, val_ld, test_ld = make_loaders()

    model = CNNLSTM_MultiTask().to(DEVICE)
    ce   = nn.CrossEntropyLoss()
    mse  = nn.MSELoss()
    opt  = optim.Adam(model.parameters(), lr=LR)

    best_val = 1e9
    train_losses, val_losses = [], []

    for ep in range(1, EPOCHS+1):
        model.train()
        tot = 0.0
        for imgs, kps_seq, labels in train_ld:
            imgs   = imgs.to(DEVICE)
            labels = labels.to(DEVICE)
            tgt_last = kps_seq[:,-1,:].to(DEVICE)

            logits, forecast = model(imgs)
            loss_cls = ce(logits, labels)
            loss_fcs = mse(forecast, tgt_last)
            loss = loss_cls + LAMBDA_FORECAST * loss_fcs

            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()

        # validasi
        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for imgs, kps_seq, labels in val_ld:
                imgs   = imgs.to(DEVICE)
                labels = labels.to(DEVICE)
                tgt_last = kps_seq[:,-1,:].to(DEVICE)
                logits, forecast = model(imgs)
                val_loss += (ce(logits, labels) + LAMBDA_FORECAST*mse(forecast, tgt_last)).item()
        val_loss /= max(1, len(val_ld))

        tr_loss = tot/len(train_ld)
        train_losses.append(tr_loss)
        val_losses.append(val_loss)

        print(f"Epoch [{ep}/{EPOCHS}] TrainLoss: {tr_loss:.4f}  ValLoss: {val_loss:.4f}")

        
        if val_loss < best_val:
            best_val = val_loss
            os.makedirs("saved_models", exist_ok=True)
            torch.save(model.state_dict(), "saved_models/multitask_cnn_lstm2.pth")

    
    plt.figure(figsize=(8,5))
    plt.plot(range(1,EPOCHS+1), train_losses, label="Train Loss", marker="o")
    plt.plot(range(1,EPOCHS+1), val_losses, label="Validation Loss", marker="s")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig("training_loss_curve.png")
    plt.show()

    # evaluasi
    model.load_state_dict(torch.load("saved_models/multitask_cnn_lstm2.pth", map_location=DEVICE))
    model.eval()

    all_pred, all_true = [], []
    mpjpe_list, mpjve_list = [], []

    with torch.no_grad():
        for imgs, kps_seq, labels in test_ld:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)
            tgt_last = kps_seq[:,-1,:].to(DEVICE)

            logits, forecast = model(imgs)
            preds = torch.argmax(logits, dim=1)

            all_pred.extend(preds.cpu().tolist())
            all_true.extend(labels.cpu().tolist())

            mpjpe_list.append(mpjpe(forecast.cpu(), tgt_last.cpu()))
            mpjve_list.append(mpjve(kps_seq.cpu(), forecast.cpu()))

    
    print("\nClassification Report ")
    from sklearn.metrics import classification_report
    print(classification_report(all_true, all_pred, target_names=["non-fall","fall"]))

    # confusion matrix 
    cm = confusion_matrix(all_true, all_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["non-fall","fall"], yticklabels=["non-fall","fall"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix - CNN+LSTM")
    plt.savefig("confusionmatrix.png")
    plt.show()
    print("Confusion matrix saved as 'confusionmatrix.png'")

    # forecasting metriks
    print("Forecasting Metrics")
    print(f"MPJPE: {np.mean(mpjpe_list):.4f}")
    print(f"MPJVE: {np.mean(mpjve_list):.4f}")

if __name__ == "__main__":
    
    import multiprocessing as mps
    mps.freeze_support()
    train()
