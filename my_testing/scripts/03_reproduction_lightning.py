#!/usr/bin/env python
# coding: utf-8

# # PyTorch Lightning Downstream Evaluation: Linear Probing & MLP Probe
# 
# Ez a notebook a befagyasztott (**frozen**) `distilled_MoRA`, `satclip` és `geoclip` embeddingek reprezentációs minőségét vizsgálja két neurális fejjel (**Linear Probe** és **MLP Probe**) GPU-n, több seeden:
# - Azonos `train/test` felosztás és `SEEDS` lista, mint a `02_reproduction_multiseed_lgbm.ipynb` notebookban.
# - Adatszivárgás-mentes (`train`-en illesztett) `StandardScaler` az `X` és `y` változókra.
# - Fokozatos CSV-mentés újraindíthatósággal és futási idő (`wall-clock time`) naplózással.

# In[1]:


import copy
import gc
import json
import os
import platform
import time
from pathlib import Path

import logging
import warnings
    
import matplotlib
matplotlib.use("Agg")

import lightning as L
from lightning.pytorch.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", message=".*IProgress not found.*")
warnings.filterwarnings("ignore", message=".*does not have many workers.*")
warnings.filterwarnings("ignore", message=".*LeafSpec.*deprecated.*")

for logger_name in [
    "lightning.pytorch",
    "lightning.pytorch.utilities.rank_zero",
    "lightning.pytorch.accelerators.cuda",
    "lightning.fabric",
    "lightning.fabric.plugins.environments.slurm",
    "pytorch_lightning",
]:
    logging.getLogger(logger_name).setLevel(logging.ERROR)

# Projekt gyökér automatikus megkeresés
ROOT_DIR = next(
    p for p in [Path.cwd(), *Path.cwd().parents]
    if (p / "embeddings").exists() and (p / "evaluation").exists()
)
EMB_DIR = ROOT_DIR / "embeddings"
DATA_DIR = ROOT_DIR / "evaluation" / "data"
RESULTS_DIR = Path.cwd() / "results_10_seed"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

torch.set_float32_matmul_precision("high")
USE_GPU = torch.cuda.is_available()
ACCELERATOR = "gpu" if USE_GPU else "cpu"

hw_info = {
    "os": f"{platform.system()} {platform.release()}",
    "gpu": torch.cuda.get_device_name(0) if USE_GPU else "None (CPU only)",
    "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if USE_GPU else 0,
    "cuda_version": torch.version.cuda,
    "pytorch": torch.__version__,
    "lightning": L.__version__,
    "accelerator": ACCELERATOR,
}
(RESULTS_DIR / "hardware_info_lightning.json").write_text(
    json.dumps(hw_info, indent=2), encoding="utf-8"
)

print("=== Experimental Setup — PyTorch Lightning ===")
for k, v in hw_info.items():
    print(f"  {k:16s}: {v}")


# In[2]:


MODELS = {
    "distilled_MoRA": EMB_DIR / "distilled_MoRA.pkl",
    "satclip": EMB_DIR / "satclip.pkl",
    "geoclip": EMB_DIR / "geoclip.pkl",
}

HEADS = ["linear", "mlp"]

SEEDS = [42, 7, 123, 256, 512, 1024, 2024, 2025, 2026, 9999]

GRID_TASKS = ["POP", "CRI", "NTL"]
COUNTY_TASKS = ["EDU", "ELD", "HOU", "HSR"]

TRAIN_CFG = {
    "linear": {"lr": 5e-3, "weight_decay": 1e-4, "max_epochs": 150, "patience": 15},
    "mlp":    {"lr": 5e-4, "weight_decay": 1e-3, "max_epochs": 150, "patience": 15},
}

BATCH_SIZE = {"grid": 4096, "county": 64}

RAW_CSV = RESULTS_DIR / "lightning_multiseed_raw.csv"
SUMMARY_CSV = RESULTS_DIR / "lightning_multiseed_summary.csv"
TIMING_CSV = RESULTS_DIR / "lightning_multiseed_timing.csv"


# In[3]:


grid_level_data = pd.read_pickle(DATA_DIR / "grid_level_data.pkl")
county_level_data = pd.read_pickle(DATA_DIR / "county_level_data.pkl")
h3_mapping = pd.read_pickle(DATA_DIR / "lv6_h3_to_cityandcountyname.pkl")


def load_completed_runs(csv_path: Path) -> set[tuple[str, str, str, int]]:
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    return set(zip(df["model"], df["head"], df["task"], df["seed"].astype(int)))


def append_result_rows(csv_path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    write_header = not csv_path.exists()
    pd.DataFrame(rows).to_csv(csv_path, mode="a", header=write_header, index=False)


def build_datasets(emb_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grid_df = pd.merge(emb_df, grid_level_data, on="h3", how="inner")

    mapped = pd.merge(emb_df, h3_mapping, on="h3", how="inner")
    county_embeddings = (
        mapped.groupby("county_code")["ebd"]
        .agg(lambda group: np.mean(list(group), axis=0))
        .reset_index()
    )
    del mapped
    gc.collect()

    county_df = pd.merge(county_embeddings, county_level_data, on="county_code", how="inner")
    del county_embeddings
    gc.collect()

    return grid_df, county_df


# In[4]:


class EmbeddingProbeRegressor(L.LightningModule):
    def __init__(
        self,
        in_dim: int,
        head_type: str = "linear",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.save_hyperparameters()

        if head_type == "linear":
            self.net = nn.Linear(in_dim, 1)
        elif head_type == "mlp":
            self.net = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 1),
            )
        else:
            raise ValueError(f"Ismeretlen head_type: {head_type}")

        self.criterion = nn.MSELoss()
        self.best_val_loss = float("inf")
        self.best_state_dict = None
        self.best_epoch = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = self.criterion(self(x), y)
        self.log("train_loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        loss = self.criterion(self(x), y)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=False)
        return loss

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return
        val_loss = self.trainer.callback_metrics.get("val_loss")
        if val_loss is not None and val_loss.item() < self.best_val_loss:
            self.best_val_loss = val_loss.item()
            self.best_epoch = self.current_epoch
            self.best_state_dict = copy.deepcopy(
                {k: v.detach().cpu() for k, v in self.state_dict().items()}
            )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
        }


# In[5]:


def run_single_probe(
    X_all: np.ndarray,
    y_all: np.ndarray,
    head_type: str,
    level: str,
    seed: int,
) -> dict:
    L.seed_everything(seed, workers=True, verbose=False)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=seed
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15, random_state=seed
    )

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_s = x_scaler.fit_transform(X_train).astype(np.float32)
    X_val_s = x_scaler.transform(X_val).astype(np.float32)
    X_test_s = x_scaler.transform(X_test).astype(np.float32)

    y_train_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel().astype(np.float32)
    y_val_s = y_scaler.transform(y_val.reshape(-1, 1)).ravel().astype(np.float32)

    bs = BATCH_SIZE[level]
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_s), torch.from_numpy(y_train_s)),
        batch_size=bs,
        shuffle=True,
        num_workers=0,
        pin_memory=USE_GPU,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val_s), torch.from_numpy(y_val_s)),
        batch_size=bs * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=USE_GPU,
    )

    cfg = TRAIN_CFG[head_type]
    model = EmbeddingProbeRegressor(
        in_dim=X_all.shape[1],
        head_type=head_type,
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )

    trainer = L.Trainer(
        max_epochs=cfg["max_epochs"],
        accelerator=ACCELERATOR,
        devices=1,
        precision="32-true",
        callbacks=[EarlyStopping(monitor="val_loss", patience=cfg["patience"], mode="min")],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        deterministic=False
    )

    t0 = time.perf_counter()
    trainer.fit(model, train_loader, val_loader)
    elapsed = time.perf_counter() - t0

    if model.best_state_dict is not None:
        model.load_state_dict(model.best_state_dict)

    device = torch.device("cuda" if USE_GPU else "cpu")
    model.to(device).eval()

    preds_s = []
    with torch.no_grad():
        for start in range(0, len(X_test_s), 2048):
            xb = torch.from_numpy(X_test_s[start : start + 2048]).to(device)
            preds_s.append(model(xb).cpu().numpy())

    y_pred_s = np.concatenate(preds_s)
    y_pred = y_scaler.inverse_transform(y_pred_s.reshape(-1, 1)).ravel()

    test_r2 = float(r2_score(y_test, y_pred))
    test_rmse = float(root_mean_squared_error(y_test, y_pred))
    best_epoch = int(model.best_epoch)

    del model, trainer, train_loader, val_loader
    if USE_GPU:
        torch.cuda.empty_cache()

    return {
        "test_r2": test_r2,
        "test_rmse": test_rmse,
        "best_epoch": best_epoch,
        "wall_clock_sec": round(elapsed, 3),
    }


# In[6]:

def main():
    completed = load_completed_runs(RAW_CSV)
    all_tasks = GRID_TASKS + COUNTY_TASKS
    total_planned = len(MODELS) * len(HEADS) * len(all_tasks) * len(SEEDS)
    print(f"Kész futások: {len(completed)} / {total_planned}")

    for model_name, emb_path in MODELS.items():
        pending_model = [
            (h, t, s)
            for h in HEADS for t in all_tasks for s in SEEDS
            if (model_name, h, t, s) not in completed
        ]
        if not pending_model:
            print(f"[SKIP] {model_name}: minden futás kész.")
            continue

        print(f"\n{'=' * 70}\nModell betöltése: {model_name} ({emb_path.name})")
        emb_df = pd.read_pickle(emb_path)
        grid_df, county_df = build_datasets(emb_df)
        del emb_df
        gc.collect()

        task_plan = (
            [("grid", t, grid_df) for t in GRID_TASKS]
            + [("county", t, county_df) for t in COUNTY_TASKS]
        )

        for level, task, df in task_plan:
            pending_task = [
                (h, s) for h in HEADS for s in SEEDS
                if (model_name, h, t := task, s) not in completed
            ]
            if not pending_task:
                continue

            sub = df[["ebd", task]].dropna(subset=[task])
            X_all = np.vstack(sub["ebd"].values).astype(np.float32)
            y_all = sub[task].to_numpy(dtype=np.float32)
            del sub

            for head in HEADS:
                pending_seeds = [s for s in SEEDS if (model_name, head, task, s) not in completed]
                if not pending_seeds:
                    continue

                r2s, times = [], []
                for seed in pending_seeds:
                    res = run_single_probe(X_all, y_all, head, level, seed)
                    row = {
                        "model": model_name,
                        "head": head,
                        "level": level,
                        "task": task,
                        "seed": seed,
                        **res,
                    }
                    append_result_rows(RAW_CSV, [row])
                    completed.add((model_name, head, task, seed))
                    r2s.append(row["test_r2"])
                    times.append(row["wall_clock_sec"])

                    print(
                        f"  [{model_name:14s} | {head:6s} | {task:3s} | seed={seed:4d}] "
                        f"R2={row['test_r2']:.4f} | RMSE={row['test_rmse']:.4f} | "
                        f"ep={row['best_epoch']:3d} | {row['wall_clock_sec']:.2f}s"
                    )

                print(
                    f"  --> {model_name} | {head} | {task}: "
                    f"R2={np.mean(r2s):.4f}±{np.std(r2s, ddof=1) if len(r2s) > 1 else 0:.4f}, "
                    f"össz. idő={sum(times):.1f}s"
                )

            del X_all, y_all
            gc.collect()

        del grid_df, county_df
        gc.collect()


    # In[7]:


    raw_df = pd.read_csv(RAW_CSV)

    summary_df = (
        raw_df.groupby(["model", "head", "level", "task"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            r2_mean=("test_r2", "mean"),
            r2_std=("test_r2", "std"),
            rmse_mean=("test_rmse", "mean"),
            rmse_std=("test_rmse", "std"),
            time_mean_sec=("wall_clock_sec", "mean"),
        )
    )
    summary_df["R2 (mean ± std)"] = summary_df.apply(
        lambda r: f"{r['r2_mean']:.4f} ± {r['r2_std']:.4f}", axis=1
    )
    summary_df.to_csv(SUMMARY_CSV, index=False)

    for head in HEADS:
        print(f"\n=== Test R_squared — {head.upper()} Probe (mean ± std) ===")
        piv = (
            summary_df[summary_df["head"] == head]
            .pivot(index="task", columns="model", values="R2 (mean ± std)")
            .reindex(GRID_TASKS + COUNTY_TASKS)
        )
        print(piv.to_string())

    lgbm_summary_path = RESULTS_DIR / "lgbm_multiseed_summary.csv"
    if lgbm_summary_path.exists():
        lgbm_s = pd.read_csv(lgbm_summary_path)
        lgbm_s["head"] = "lightgbm"
        combined = pd.concat(
            [summary_df[["model", "head", "task", "R2 (mean ± std)"]],
             lgbm_s[["model", "head", "task", "R2 (mean ± std)"]]],
            ignore_index=True,
        )
        print("\n=== Teljes összevetés: Linear Probe vs. MLP Probe vs. LightGBM ===")
        print(
            combined.pivot(index="task", columns=["model", "head"], values="R2 (mean ± std)")
            .reindex(GRID_TASKS + COUNTY_TASKS)
            .to_string()
        )


    # In[10]:

    res_dir = Path("results") if Path("results").exists() else Path("my_testing/results")
    
    lgbm_path = Path("results/lgbm_multiseed_raw.csv")
    if lgbm_path.exists():
        lgbm = pd.read_csv(lgbm_path)
        
        nn = raw_df

        tasks = ["POP", "EDU", "ELD", "HSR", "CRI", "NTL", "HOU"]
        paper_mora = [0.83, 0.85, 0.81, 0.81, 0.76, 0.62, 0.70]

        def get_r2_col(df):
            for c in df.columns:
                if c.lower() in ["r2", "r_squared", "test_r2", "test_r_squared"]:
                    return c
            raise KeyError(f"Nem található R2 oszlop. Elérhető oszlopok: {list(df.columns)}")

        def get_stats(df, model, head=None):
            r2_col = get_r2_col(df)
            sub = df[df["model"] == model] if head is None else df[(df["model"] == model) & (df["head"] == head)]
            g = sub.groupby("task")[r2_col].agg(["mean", "std"]).reindex(tasks)
            return g["mean"].values, g["std"].values

        mora_lgbm_m, mora_lgbm_s = get_stats(lgbm, "distilled_MoRA")
        mora_mlp_m, mora_mlp_s   = get_stats(nn, "distilled_MoRA", "mlp")
        mora_lin_m, mora_lin_s   = get_stats(nn, "distilled_MoRA", "linear")
        sat_lgbm_m, sat_lgbm_s   = get_stats(lgbm, "satclip")
        geo_lgbm_m, geo_lgbm_s   = get_stats(lgbm, "geoclip")

        x = np.arange(len(tasks))
        w = 0.15

        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
        ax.bar(x - 2*w, paper_mora, w, label="Cikk: MoRA (LGBM)", color="#1f4e78")
        ax.bar(x - w,   mora_lgbm_m, w, yerr=mora_lgbm_s, capsize=2, label="Saját: Distilled MoRA (LGBM)", color="#2e75b6")
        ax.bar(x,       mora_mlp_m,  w, yerr=mora_mlp_s,  capsize=2, label="Saját: Distilled MoRA (MLP)", color="#5b9bd5")
        ax.bar(x + w,   mora_lin_m,  w, yerr=mora_lin_s,  capsize=2, label="Saját: Distilled MoRA (Linear)", color="#9dc3e6")
        ax.bar(x + 2*w, np.maximum(sat_lgbm_m, geo_lgbm_m), w, label="Legjobb baseline (SatCLIP/GeoCLIP LGBM)", color="#bfbfbf")

        ax.set_xticks(x)
        ax.set_xticklabels(tasks, fontweight="bold")
        ax.set_ylabel("Teszt R²")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
        ax.set_title("Feladatonkénti R²: Cikk vs. Saját kiértékelők (mean ± std)", fontsize=11, fontweight="bold")
        plt.tight_layout()

        out_path = RESULTS_DIR / "slide7_results.png"
        plt.savefig(out_path, dpi=300)
        print(f"Mentve ide: {out_path.resolve()}")
        plt.close(fig)


# In[ ]:

if __name__ == "__main__":
    main()