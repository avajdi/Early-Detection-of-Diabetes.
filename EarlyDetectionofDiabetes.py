

import numpy as np
from pathlib import Path
import pandas as pd
from typing import Dict, List, Tuple, Any
import json, os
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, f1_score
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from spyder_kernels.utils.iofuncs import load_dictionary
%matplotlib qt
def interval_assign(x, y, c, how="left", fill_value=np.nan):
    """
    x, y: 1D arrays of equal length (x must be strictly increasing after sorting)
    c: 1D query points
    how: "left" -> y_n ; "mid" -> (y_n + y_{n+1})/2 on [x_n, x_{n+1})
    """
    x = np.asarray(x); y = np.asarray(y); c = np.asarray(c)

    # sort by x if not already strictly increasing
    if not np.all(np.diff(x) > 0):
        order = np.argsort(x)
        x, y = x[order], y[order]

    # for each c_i find n s.t. x_n <= c_i < x_{n+1}
    idx = np.searchsorted(x, c, side="right") - 1

    # valid intervals are 0..len(x)-2
    valid = (idx >= 0) & (idx < len(x) - 1)
    idx_clipped = np.clip(idx, 0, len(x) - 2)

    if how == "left":
        z = y[idx_clipped]
    elif how == "mid":
        z = 0.5 * (y[idx_clipped] + y[idx_clipped + 1])
    else:
        raise ValueError("how must be 'left' or 'mid'")

    # apply fill for out-of-bounds queries
    if not np.all(valid):
        z = z.astype(float, copy=True)
        z[~valid] = fill_value
    return z

def _clean_state_dict(model):
    # Handles DataParallel/DDP transparently
    return model.module.state_dict() if hasattr(model, "module") else model.state_dict()

# -----------------------------
# 1) PREPROCESSING
# -----------------------------
def preprocess_cgm_to_bags( dlycgm, PrWstoUse = [0,1,2,3,4,5], minNumday=8,
                           add_time_encoding: bool = True, add_LE: bool = True 
                           ):
       
    Diags=[]
    bags=[]
    for i in range(len(dlycgm)):
        
        lst= [dlycgm[i][f"weeks_{ws}_hours_0"] for ws in PrWstoUse 
               if isinstance(dlycgm[i][f"weeks_{ws}_hours_0"], np.ndarray)]
        if len(lst) > 0 :
            bag = np.concatenate(lst, axis=0).transpose(0, 2,1).astype(np.float32)
            if bag.shape[0] > minNumday:
                if not add_time_encoding :
                    bag = bag [:,[0,3],:]
                if not add_LE :
                    bag = bag [:,0:-1,:]
                bags.append(bag)
                if dlycgm[i]["Diag"] =='Yes' :
                    Diags.append(1)
                else: 
                    Diags.append(0)
                    
    Diags = np.array(Diags)           
    True_inds = np.where(Diags == 1)[0]
    False_inds =  np.where(Diags == 0)[0]        
    NumFeatures=bags[0].shape[1]
    return bags, NumFeatures, Diags, True_inds, False_inds


# -----------------------------
# 2) DATASET
# -----------------------------
class PatientDailyCGMDataset(Dataset):
    """Each item = (patient bag [Mi, F, T], label)"""
    def __init__(self, bags: List[np.ndarray], labels: np.ndarray):
        assert len(bags) == len(labels), "bags and labels length mismatch"
        self.bags = [torch.tensor(b, dtype=torch.float32) for b in bags]
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self): 
        return len(self.labels)

    def __getitem__(self, i):
        return self.bags[i], self.labels[i]


def collate_bags(batch):
    bags, ys = zip(*batch)
    return list(bags), torch.stack(ys)


# -----------------------------
# 3) MODEL (TCN + Attn MIL)
# -----------------------------
class Chomp1d(nn.Module):
    def __init__(self, chomp): 
        super().__init__()
        self.chomp = int(chomp)
    def forward(self, x): 
        return x[..., :-self.chomp] if self.chomp > 0 else x

class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=5, dil=1, pdrop=0.1):
        super().__init__()
        pad = (k-1)*dil
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, k, padding=pad, dilation=dil),
            Chomp1d(pad), nn.ReLU(), nn.Dropout(pdrop),
            nn.Conv1d(out_ch, out_ch, k, padding=pad, dilation=dil),
            Chomp1d(pad), nn.ReLU()
        )
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    def forward(self, x): 
        return self.net(x) + self.res(x)

class DayEncoder(nn.Module):
    """Encodes a day batch [B=Mi, F, T] → [B, D]"""
    def __init__(self, in_feats, chans=(64,64,128), k=5):
        super().__init__()
        blocks, c = [], in_feats
        for i, ch in enumerate(chans):
            blocks.append(TCNBlock(c, ch, k=k, dil=2**i, pdrop=0.1))
            c = ch
        self.tcn = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_dim = c
    def forward(self, x):      # x: [B, F, T]
        z = self.tcn(x)        # [B, C, T]
        z = self.pool(z).squeeze(-1)  # [B, C]
        return z

class AttnMIL(nn.Module):
    """Attention pooling over day embeddings H: [M, D] -> (Z: [D], a: [M])."""
    def __init__(self, in_dim, attn_dim=128):
        super().__init__()
        self.V = nn.Linear(in_dim, attn_dim)
        self.w = nn.Linear(attn_dim, 1, bias=False)
    def forward(self, H):
        A = torch.tanh(self.V(H))                     # [M, A]
        a = torch.softmax(self.w(A).squeeze(-1), 0)   # [M]
        Z = (a.unsqueeze(1) * H).sum(0)               # [D]
        return Z, a

class PatientMILClassifier(nn.Module):
    """day encoder -> attention MIL -> MLP head"""
    def __init__(self, in_feats, chans=(64,64,128), attn_dim=128):
    #def __init__(self, in_feats, chans=(32,32,32), attn_dim=32):
        super().__init__()
        self.encoder = DayEncoder(in_feats, chans)
        self.mil = AttnMIL(self.encoder.out_dim, attn_dim)
        self.head = nn.Sequential(
            nn.Linear(self.encoder.out_dim, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 1)
            # nn.Linear(self.encoder.out_dim, 32), nn.ReLU(), nn.Dropout(0.2),
            # nn.Linear(32, 1)
        )

    def encode_days(self, days):     # days: [Mi, T, F]
        #x = days.permute(0,2,1)      # [Mi, F, T]
        return self.encoder(days)        # [Mi, D]

    def forward_one_patient(self, days):
        H = self.encode_days(days)    # [Mi, D]
        Z, a = self.mil(H)            # [D], [Mi]
        logit = self.head(Z).squeeze(-1)  # scalar
        return logit, a

    def forward(self, bags):
        logits, attns = [], []
        for days in bags:
            lg, a = self.forward_one_patient(days)
            logits.append(lg); attns.append(a)
        return torch.stack(logits), attns


# -----------------------------
# 4) LOSS: Focal (class-specific alpha) + normalization
# -----------------------------
class NormalizedFocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2.0):
        """
        alpha: positive class weight (negatives get 1-alpha)
        gamma: focusing parameter
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        # BCE per-sample
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )
        p = torch.sigmoid(logits)
        pt = targets * p + (1 - targets) * (1 - p)  # prob of true class

        # class-specific alpha_t
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # focal modulation
        weights = alpha_t * (1 - pt).pow(self.gamma)

        # normalized weighted mean
        loss = (weights * bce).sum() / weights.sum().clamp_min(1e-8)
        return loss


# -----------------------------
# 5) EVALUATION
# -----------------------------
def evaluate(model, loader, device="cpu"):
    model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for bags, ys in loader:
            ys = ys.to(device)
            bags = [b.to(device) for b in bags]
            logits, _ = model(bags)
            probs = torch.sigmoid(logits)
            y_true.append(ys.cpu()); y_prob.append(probs.cpu())
    y_true = torch.cat(y_true).numpy()
    y_prob = torch.cat(y_prob).numpy()
    if len(np.unique(y_true)) > 1:
        prauc = average_precision_score(y_true, y_prob)
        auroc = roc_auc_score(y_true, y_prob)
    else:
        prauc = float("nan"); auroc = float("nan")
    return prauc, auroc, y_true, y_prob


def pick_threshold_by_f1(y_true: np.ndarray, y_prob: np.ndarray):
    """Return threshold that maximizes F1 on validation set."""
    if len(np.unique(y_true)) < 2:
        return 0.5, float("nan")
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns len(thr) = len(prec)-1 = len(rec)-1
    f1s = [f1_score(y_true, (y_prob >= t).astype(int)) for t in thr]
    best_idx = int(np.argmax(f1s)) if len(f1s) else 0
    return float(thr[best_idx]) if len(thr) else 0.5, float(f1s[best_idx]) if len(f1s) else float("nan")


# -----------------------------
# 6) DATA UTILS (synthetic, split, loaders)
# -----------------------------




def build_loaders(bags2, Diags2, sampling):
    val_frac = 0.2
    indsT= np.where(Diags2 == 1)[0]
    indsF= np.where(Diags2 == 0)[0]
    rng = np.random.default_rng()
    
    rng.shuffle(indsT)
    n_val = int(len(indsT)*val_frac)
    indsTvl = indsT[:n_val]
    indsTtr = indsT[n_val:]
    
    rng.shuffle(indsF)
    n_val = int(len(indsF)*val_frac)
    indsFvl = indsF[:n_val]
    indsFtr = indsF[n_val:]
    
    

    tr_bags= [bags2[b] for b in np.hstack(( indsTtr ,  indsFtr))]
    tr_Diags= Diags2[ np.hstack(( indsTtr ,  indsFtr))].astype(np.float32)
    
    vl_bags= [bags2[b] for b in np.hstack(( indsTvl ,  indsFvl))]
    vl_Diags= Diags2[ np.hstack(( indsTvl ,  indsFvl))].astype(np.float32)
    
    

    # datasets
    train_ds = PatientDailyCGMDataset(tr_bags, tr_Diags)
    val_ds   = PatientDailyCGMDataset(vl_bags,   vl_Diags)
    
    
    y_train_long = torch.tensor(tr_Diags, dtype=torch.long)

    
    if sampling: 
        weights_per_class = torch.tensor([1.0, 3.0], dtype=torch.float32)
        sample_weights = weights_per_class[y_train_long]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_ld = DataLoader(train_ds, batch_size=12, sampler=sampler, collate_fn=collate_bags)
        val_ld   = DataLoader(val_ds, batch_size=12, shuffle=False, collate_fn=collate_bags)
        print(f" sampling = {sampling}")
    else:
        sampler=[]
        train_ld = DataLoader(train_ds, batch_size=12, shuffle=True, collate_fn=collate_bags)
        val_ld   = DataLoader(val_ds, batch_size=12, shuffle=False, collate_fn=collate_bags)
        #print(f" sampling = {sampling}")

    info = {
        "patients_train": [],
        "patients_val": [],
        "feature_names": [],
        "F": tr_bags[0].shape[1] if len(tr_bags) else None
    }
    return train_ld, val_ld, tr_Diags, vl_Diags, info, train_ds, sampler

def sampler_vlts(bags2, Diags2, sampling):
    val_frac = 1
    indsT= np.where(Diags2 == 1)[0]
    indsF= np.where(Diags2 == 0)[0]
    
    if sampling: 
        rng = np.random.default_rng()
        
        n_val = int(len(indsT)*val_frac)
        indsTvl = np.random.choice(indsT, size=n_val, replace=True)
        
        n_val = int(len(indsF)*val_frac)
        indsFvl = np.random.choice(indsF, size=n_val, replace=True)
    else: 
        indsTvl = indsT
        indsFvl = indsF
    
    
    vl_bags= [bags2[b] for b in np.hstack(( indsTvl ,  indsFvl))]
    vl_Diags= Diags2[ np.hstack(( indsTvl ,  indsFvl))].astype(np.float32)
    
    
    val_ds   = PatientDailyCGMDataset(vl_bags,   vl_Diags)
    val_ld   = DataLoader(val_ds, batch_size=12, shuffle=False, collate_fn=collate_bags)
    info = {
        "patients_train": [],
        "patients_val": [],
        "feature_names": [],
        "F": vl_bags[0].shape[1] if len(vl_bags) else None
    }
    return val_ld, vl_Diags ,info

def inference(
    tr0_bags, tr0_Diags,
    device=None,
    modelpath =None,
    rep=None,
    sampling = False
):
    
   # _, val_ld, _, yv, info, _, _ = build_loaders(tr0_bags, tr0_Diags,False)
    val_ld, yv, info = sampler_vlts(tr0_bags, tr0_Diags,sampling)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print("Using:", device)

    F = info["F"]
    if F is None:
        raise RuntimeError("No training data after preprocessing; check coverage thresholds.")

    model = PatientMILClassifier(in_feats=F).to(device)
    state = torch.load(modelpath, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    allauroc=[] 
    allfprtpr=[]
    allprauc=[]
    allf1=[]
    allthr=[]
    for rr in range(rep):  
        all_true, all_prob = [], []
        with torch.no_grad():
            for bags, ys in val_ld:
                ys = ys.to(device)
                bags = [b.to(device) for b in bags]
                logits, _ = model(bags)
                probs = torch.sigmoid(logits).squeeze(-1).detach().cpu().numpy()
                all_true.append(ys.detach().cpu().numpy())
                all_prob.append(probs)   
        y_true = np.concatenate(all_true)
        y_prob = np.concatenate(all_prob)
        prauc = average_precision_score(y_true, y_prob)
        auroc = roc_auc_score(y_true, y_prob)
        thr, f1 = pick_threshold_by_f1(y_true, y_prob)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        allauroc.append(auroc)
        allfprtpr.append([fpr,tpr])
        allprauc.append(prauc)
        allf1.append(f1)
        allthr.append(thr)
        
        #_, val_ld, _, yv, info, _, _ = build_loaders(tr0_bags, tr0_Diags,False)
        val_ld, yv, info = sampler_vlts(tr0_bags, tr0_Diags,sampling)
    

    print(f"mean auroc = {np.mean(np.array(allauroc))}, median auroc = {np.median(np.array(allauroc))}")
    return { "fprtpr" :allfprtpr, "aucroc" :allauroc , "prauc" :allprauc, "f1" :allf1, "thr" :allthr  }



def train_and_eval3(
    tr0_bags, tr0_Diags,
    train_epochs=2000,
    lr=1e-3,
    weight_decay=1e-4,
    alpha=0.83,
    sampling = True,
    gamma=2.0,
    device=None,
    patience=500,             
    min_delta=1e-4,         
    ema_beta=0.3,            
    auc_metric="auroc",     
    seed=42,
    modelpath=None
):
   
    torch.manual_seed(seed); np.random.seed(seed)

    train_ld, val_ld, ytr, yv, info, train_ds, sampler = build_loaders(tr0_bags, tr0_Diags,sampling)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print("Using:", device)

    F = info["F"]
    if F is None:
        raise RuntimeError("No training data after preprocessing; check coverage thresholds.")

    model = PatientMILClassifier(in_feats=F).to(device)
    criterion = NormalizedFocalLoss(alpha=alpha, gamma=gamma)
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    #scheduler = torch.optim.lr_scheduler.MultiStepLR(optim, milestones=[200], gamma=0.1)
    
    best_wts = None
    best_state =None
    best_auc_ema = -float("inf")
    auc_ema = None
    bad_epochs = 0
    besttrloss =1000
    best_val_loss = float("inf")
    ema_val_loss = None
    def _chosen_auc(y_true, y_prob):
        if auc_metric.lower() == "prauc":
            return average_precision_score(y_true, y_prob)
        else:
            return roc_auc_score(y_true, y_prob)

    for epoch in range(train_epochs):
        if sampling: 
            train_ld = DataLoader(train_ds, batch_size=12, sampler=sampler, collate_fn=collate_bags)
        # ===== Train =====
        model.train()
        running_loss, n = 0.0, 0
        for bags, ys in train_ld:
            ys = ys.to(device)
            bags = [b.to(device) for b in bags]
            logits, _ = model(bags)
            loss = criterion(logits, ys)
            optim.zero_grad()
            loss.backward()
            optim.step()
            running_loss += loss.item() * ys.size(0)
            n += ys.size(0)
        train_loss = running_loss / max(n, 1)
        #scheduler.step()
        if epoch == 0:
            start_train_loss =train_loss
        # ===== Validate =====
        model.eval()
        val_running_loss, m = 0.0, 0
        all_true, all_prob = [], []
        with torch.no_grad():
            for bags, ys in val_ld:
                ys = ys.to(device)
                bags = [b.to(device) for b in bags]
                logits, _ = model(bags)
                batch_loss = criterion(logits, ys)
                val_running_loss += batch_loss.item() * ys.size(0)
                m += ys.size(0)               
                probs = torch.sigmoid(logits).squeeze(-1).detach().cpu().numpy()
                all_true.append(ys.detach().cpu().numpy())
                all_prob.append(probs)
        y_true = np.concatenate(all_true) if all_true else np.array([])
        y_prob = np.concatenate(all_prob) if all_prob else np.array([])
        val_loss = val_running_loss / max(m, 1)
        # Metrics
        try:
            val_prauc = average_precision_score(y_true, y_prob)
        except Exception:
            val_prauc = float("nan")
        try:
            val_auroc = roc_auc_score(y_true, y_prob)
        except Exception:
            val_auroc = float("nan")
        # Pick the target AUC
        try:
            val_auc = _chosen_auc(y_true, y_prob)
        except Exception:
            val_auc = float("nan")
        # EMA smoothing of the target AUC
        if np.isnan(val_auc):
            # No update; treat as no improvement
            bad_epochs += 1
            msg_impr = "nan"
        else:
            auc_ema = val_auc if auc_ema is None else (ema_beta * val_auc + (1 - ema_beta) * auc_ema)
            ema_val_loss = val_loss if ema_val_loss is None else (ema_beta*val_loss + (1-ema_beta)*ema_val_loss)
            #improved = ((auc_ema - best_auc_ema) > min_delta ) and train_loss < 0.95 * start_train_loss
            improved = ( (best_val_loss - ema_val_loss) > min_delta ) and train_loss < 0.95 * start_train_loss
            if improved:
                besttrloss= train_loss
                best_val_loss = ema_val_loss
                best_auc_ema = auc_ema
                #best_wts = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_state = {k: v.detach().cpu().clone() for k, v in _clean_state_dict(model).items()}
                bad_epochs = 0
                msg_impr = "↑"
            else:
                bad_epochs += 1
                msg_impr = "—"
        print(f"Epoch {epoch+1:03d}/{train_epochs} | "
              f"train_loss={train_loss:.4f} | "
              f"PR-AUC={val_prauc if not np.isnan(val_prauc) else float('nan'):.3f} "
              f"AUROC={val_auroc if not np.isnan(val_auroc) else float('nan'):.3f} | "
              #f"{auc_metric.upper()}(ema)={(auc_ema if auc_ema is not None else float('nan')):.4f} {msg_impr} | "
              f"Val_loss(ema)={(ema_val_loss if ema_val_loss is not None else float('nan')):.4f} {msg_impr} | "
              f"patience={bad_epochs}/{patience}")
        if bad_epochs >= patience:
            print("Early stopping (AUC) triggered.")
            break

    # ===== Restore best weights =====
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        if modelpath is not None:
            Path(os.path.dirname(modelpath)).mkdir(parents=True, exist_ok=True)
            torch.save(best_state, modelpath)
            
        
    # ===== Final evaluation on validation =====
    model.eval()
    all_true, all_prob = [], []
    val_running_loss, m = 0.0, 0
    with torch.no_grad():
        for bags, ys in val_ld:
            ys = ys.to(device)
            bags = [b.to(device) for b in bags]
            logits, _ = model(bags)
            batch_loss = criterion(logits, ys)
            val_running_loss += batch_loss.item() * ys.size(0)
            m += ys.size(0)               
            probs = torch.sigmoid(logits).squeeze(-1).detach().cpu().numpy()
            all_true.append(ys.detach().cpu().numpy())
            all_prob.append(probs)

    y_true = np.concatenate(all_true)
    y_prob = np.concatenate(all_prob)
    prauc = average_precision_score(y_true, y_prob)
    auroc = roc_auc_score(y_true, y_prob)
    thr, f1 = pick_threshold_by_f1(y_true, y_prob)
    val_loss = val_running_loss / max(m, 1)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    #plt.figure()
    # plt.plot(fpr, tpr, label=f"ROC (AUC={auroc:.3f})")
    # plt.plot([0, 1], [0, 1], linestyle="--")
    # plt.xlabel("False Positive Rate")
    # plt.ylabel("True Positive Rate")
    # plt.title("Validation ROC")
    # plt.legend(loc="lower right")
    # plt.show()

    print("\n=== Final Validation ===")
    print(f"PR-AUC: {prauc:.3f} | AUROC: {auroc:.3f} | Best-F1 threshold: {thr:.3f} | F1: {f1:.3f}")

    return {
        "val_loss" : val_loss,
        "trloss" : besttrloss,
        "valroc" :[fpr,tpr],
        "model": model,
        "info": info,
        "val_metrics": {"prauc": prauc, "auroc": auroc, "best_thr": thr, "best_f1": f1},
    }

def run_for_alpha(tr0_bags, tr0_Diags, alpha: float, sampling: bool, base_seed: int, out_path: str, Rst:int, Ren:int):

    out = Path(out_path)
    done = set()
    if out.exists():
        with out.open("r") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add(r["i"])
    
    res= []
    train_epochs=2000; lr=1e-5; weight_decay=1e-4; gamma=2.0; device=None ; patience=1500; min_delta=1e-4; ema_beta=0.5; auc_metric="auroc";
    #for i in range(total_runs):
    for i in range(Rst, Ren, 1):
        if i in done:
            continue
        modelpath= f"models/deepv8/m{i}.pt"
        se = base_seed + i
        A = train_and_eval3(
            tr0_bags, tr0_Diags,
            train_epochs,
            lr,
            weight_decay,
            alpha,
            sampling,
            gamma,
            device,
            patience,             
            min_delta,       
            ema_beta,          
            auc_metric,
            se,
            modelpath)
        roc = A.get("valroc")
        
        res.append(roc)
        rec = {
        "i": i, "trloss" : A.get("trloss"), "val_loss" : A.get("val_loss"),
        "roc": [np.asarray(x).tolist() for x in roc]  }
        with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        print(f" sampling= {sampling}  Run {i}")
    return res
# # -----------------------------
# # 8) RUN 
# # -----------------------------

data, error = load_dictionary("DEEPdata.spydata")  
bags, NumFeatures, Diags, True_inds, False_inds = preprocess_cgm_to_bags( data['dlycgm'], PrWstoUse = [0,1,2,3,4, 5], minNumday=8,
                              add_time_encoding = True, add_LE = True 
                              )

ts_inds_F= False_inds[539:674]
ts_inds_T= True_inds[47:58]

tr0_inds_F= False_inds[0:539]
tr0_inds_T= True_inds[0:47]

tr0_bags= [bags[b] for b in np.hstack((tr0_inds_T , tr0_inds_F))]
tr0_Diags= Diags[ np.hstack((tr0_inds_T , tr0_inds_F))]

ts_bags= [bags[b] for b in np.hstack((ts_inds_T , ts_inds_F))]
ts_Diags= Diags[ np.hstack((ts_inds_T , ts_inds_F))]



base_seed = 1234
outpath= f"models/deepv8/fprtpr.jsonl"
Rst=15; Ren=25;
res = run_for_alpha(tr0_bags, tr0_Diags, 0.91, False,  base_seed, outpath, Rst, Ren)

    


i=16
res=inference(
    tr0_bags, tr0_Diags,
    device=None,
    modelpath =f"models/deepv6/m{i}.pt",
    rep=20,
    sampling = True)  
    


plt.figure()
c=np.arange(0.01,0.98,0.02)
alltpr_c=[]
for r in res["fprtpr"]:
        uu=interval_assign(r[0], r[1], c, how="left", fill_value=np.nan)
        alltpr_c.append(uu)
A = np.array(alltpr_c)       # shape (N, M)


data = A
median = np.median(data, axis=0)
q25 = np.percentile(data, 25, axis=0)
q75 = np.percentile(data, 75, axis=0)
plt.plot(c, median, color='red', marker='', label="Median-true postive rates")
plt.fill_between(c, q25, q75, color='red', alpha=0.4, label="IQR (25–75%)")

plt.title( f"{i}, {np.median(res["aucroc"])}" )

    

i=19
res=inference(
    ts_bags, ts_Diags,
    device=None,
    modelpath =f"models/deepv6/m{i}.pt",
    rep=1,
    sampling = False)  
    


plt.figure()
c=np.arange(0.01,0.98,0.02)
alltpr_c=[]
for r in res["fprtpr"]:
        uu=interval_assign(r[0], r[1], c, how="left", fill_value=np.nan)
        alltpr_c.append(uu)
A = np.array(alltpr_c)       # shape (N, M)


plt.plot(A[0,],(A[0,]*10) /(A[0,]*10+ c*135))

plt.plot(res["fprtpr"][0][0], res["fprtpr"][0][1])
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("1-Specificity", fontsize=14)
plt.ylabel("Sensitivity", fontsize=14)

plt.annotate("AUROC = 0.85",
             xy=(.435,.8),         
             xytext=(0.6,0.2),   
             arrowprops=dict(arrowstyle="->", color="white"), fontsize=12)


plt.annotate("1-Specificity = 0.23",
             xy=(0.23,.9),         
             xytext=(0.4,0.75),   
             arrowprops=dict(arrowstyle="->", color="white"), fontsize=12)

plt.annotate("Sensitivity = 0.9",
             xy=(0.23,.895),         # point being annotated
             xytext=(0.4,0.8),   # location of the text
             arrowprops=dict(arrowstyle="->", color="black"), fontsize=12)



plt.plot(res["fprtpr"][0][1], res["fprtpr"][0][1]*10/(res["fprtpr"][0][1]*10 + res["fprtpr"][0][0]*135))


data = A
median = np.median(data, axis=0)
q25 = np.percentile(data, 25, axis=0)
q75 = np.percentile(data, 75, axis=0)
plt.plot(c, median, color='red', marker='', label="Median-true postive rates")
plt.fill_between(c, q25, q75, color='red', alpha=0.4, label="IQR (25–75%)")

plt.title( f"{i}, {np.median(res["aucroc"])}" )
    
    
    
    
    

    