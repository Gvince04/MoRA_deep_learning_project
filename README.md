# MoRA Reprodukció — Futtatási útmutató

Ez a kódtár a **MoRA: Mobility as the Backbone for Geospatial Representation Learning at Scale** (Wen et al., ICLR 2026, `arXiv:2506.01297`) cikk reprodukcióját és neurális hálós (`Linear` és `MLP` probe) kiterjesztését tartalmazza.

* **GitHub repository:** `https://github.com/Gvince04/MoRA_deep_learning_project`
* **Bemutatott verzió (commit hash):** `6f06326` *(frissítsd az aktuális `git rev-parse --short HEAD` értékkel, ha még módosítasz rajta)*
* **Csapat (L laborcsoport):** Giricz Vince, Kormányos Antal, Szerencse Donát

---

## 1. Mappastruktúra

* `pretrained_distilled_model/` — A szerzők által kiadott `distilled_MoRA.pth` súlyok és a gömbi harmonikus (`SphericalHarmonics`) koordináta-kódoló.
* `embeddings/` — A kiadott befagyasztott reprezentációk (`distilled_MoRA` 128d, `SatCLIP` 256d, `GeoCLIP` 512d).
* `evaluation/` — A szerzők eredeti `utils.py` segédfüggvényei és a 7 publikus downstream feladat adatai (`POP`, `CRI`, `NTL`, `EDU`, `ELD`, `HOU`, `HSR`).
* `my_testing/` — Saját reprodukciós és kiterjesztő notebookok:
  * `01_distilled_MoRA_testing.ipynb` — A `distilled_MoRA.pth` checkpoint és az inferencia-lánc ellenőrzése.
  * `02_reproduction_multiseed_lgbm.ipynb` — 10 seedes LightGBM kiértékelés (`210` futás) a szerzők hiperparamétereivel.
  * `03_reproduction_lightning.ipynb` — PyTorch Lightning `Linear` és `MLP` probe kiértékelés (`5` seed, `210` futás) és az ábrák generálása.
* `my_testing/results/` — A teljes mérési nyersanyagok (`lgbm_multiseed_raw.csv`, `lightning_multiseed_raw.csv`) és a generált ábrák.

---

## 2. Környezet telepítése

Ajánlott Python 3.10+ környezet (`uv`, `venv` vagy `conda`) használata.

```bash
git clone https://github.com/Gvince04/MoRA_deep_learning_project.git
cd MoRA_deep_learning_project

# Virtuális környezet létrehozása és aktiválása
python -m venv .venv
source .venv/bin/activate  # Windows WSL2 / Linux esetén

# Szükséges csomagok telepítése
pip install torch pytorch-lightning lightgbm scikit-learn pandas numpy matplotlib seaborn jupyterlab
```

*(Megjegyzés: a PyTorch Lightning futtatásához CUDA-képes GPU ajánlott, de CPU-n is lefut.)*

---

## 3. A fő eredmények reprodukálása

1. Indítsd el a JupyterLabot a projekt gyökérkönyvtárából:
   ```bash
   jupyter lab
   ```
2. Nyisd meg és futtasd végig sorrendben a `my_testing/` mappában található három notebookot (`Run -> Run All Cells`):
   * **`01_distilled_MoRA_testing.ipynb`** — Ellenőrzi, hogy a publikus `.pth` fájl a 8000. epochból származik, és teszteli a koordináta-alapú előrejelzést.
   * **`02_reproduction_multiseed_lgbm.ipynb`** — Lefuttatja a 10 seedes (`[42, 7, 123, 256, 512, 777, 1024, 2025, 4096, 9999]`) LightGBM benchmarkot mind a 3 modellen és mind a 7 feladaton, majd elmenti az eredményeket a `my_testing/results/lgbm_multiseed_raw.csv` fájlba.
   * **`03_reproduction_lightning.ipynb`** — Lefuttatja az 5 seedes (`[42, 7, 123, 256, 512]`) PyTorch Lightning `Linear` és `MLP` probe kiértékelést (kizárólag a tanítóhalmazon illesztett `StandardScaler`-rel), elmenti a `my_testing/results/lightning_multiseed_raw.csv` fájlt, és kirajzolja az összehasonlító ábrákat.

*(Minden notebook hibatűrő CSV-naplózással készült: ha a futás megszakad, újraindításkor automatikusan a már kész soroktól folytatja a mérést.)*