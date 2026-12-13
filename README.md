# MoRA — Deep Learning Projekt (Reprodukció és Neurális Kiértékelés)

Ez a repository az eredeti MoRA projekt ([README_original.md](README_original.md)) klónja, kibővítve a saját kiértékelési és optimalizálási kísérleteinkkel a `my_testing/` mappában.

- **GitHub repository:** `https://github.com/Gvince04/MoRA_deep_learning_project`
- **Bemutatott verzió (commit hash):** `<git rev-parse --short HEAD>`
- **Csapat (L laborcsoport):** Giricz Vince, Kormányos Antal, Szerencse Donát

---

## 1. Mappastruktúra

- `pretrained_distilled_model/` — A szerzők által kiadott `distilled_MoRA.pth` súlyok és a gömbi harmonikus (`SphericalHarmonics`) koordináta-kódoló.
- `embeddings/` — A befagyasztott reprezentációk (`distilled_MoRA` 128d, `SatCLIP` 256d, `GeoCLIP` 512d) és az előállításukhoz használt `get_embeddings.ipynb`.
- `evaluation/` — A szerzők eredeti `utils.py` segédfüggvényei és a 7 publikus downstream feladat adatai (`POP`, `CRI`, `NTL`, `EDU`, `ELD`, `HOU`, `HSR`).
- `my_testing/` — Saját reprodukciós, kiértékelési és klaszteres fájlok:
  - `01_distilled_MoRA_testing.ipynb` — A `distilled_MoRA.pth` checkpoint (8000. epoch) és az inferencia-lánc ellenőrzése.
  - `02_reproduction_multiseed_lgbm.ipynb` — 10 seedes LightGBM kiértékelés (`210` futás) a szerzők hiperparamétereivel.
  - `03_reproduction_lightning.ipynb` — PyTorch Lightning `Linear` és `MLP` probe kiértékelés (`5` seed, `210` futás) és az összehasonlító ábrák generálása.
  - `scripts/03_reproduction_lightning.py` — A PyTorch Lightning kiértékelés 10 seedes (`420` futásos), klaszteres szkript változata.
  - `scripts/04_reproduction_pytorch_fast.py` — Optimalizált, VRAM-rezidens natív PyTorch verzió `--model` paraméterrel és párhuzamosítható CSV-mentéssel.
  - `slurm/` — Slurm batch konfigurációk a Deep klaszterhez (`run_lightning.sh`, `run_fast_array.sh`).
  - `requirements/` — Csomaglisták lokális (`requirements.txt`) és klaszteres (`requirements_cluster.txt`) környezethez.
  - `results/` — A mérési nyersanyagok (`*.csv`), hardverinformációk (`*.json`) és generált ábrák (`*.png`).

---

## 2. Környezet telepítése

### Lokális környezet (`uv` — ajánlott)
A lokális fejlesztés [`uv`](https://docs.astral.sh/uv/) segítségével történt. A gyökérben található `pyproject.toml` és `uv.lock` fájlok alapján a környezet egy paranccsal reprodukálható (Python 3.10+):

```bash
git clone [https://github.com/Gvince04/MoRA_deep_learning_project.git](https://github.com/Gvince04/MoRA_deep_learning_project.git)
cd MoRA_deep_learning_project
uv sync
```

Alternatívaként hagyományos `venv` + `pip` használatával:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows WSL2 / Linux esetén
pip install -r my_testing/requirements/requirements.txt
```

### Deep klaszter (Conda + Slurm)
A klaszteren a `dl` Conda-környezet került használatra; a pontos csomagverziók a `my_testing/requirements/requirements_cluster.txt` fájlban találhatók:

```bash
source /shared/anaconda/anaconda/bin/activate
conda activate dl
pip install -r my_testing/requirements/requirements_cluster.txt
```

*(Megjegyzés: a neurális probe-ok futtatásához CUDA-képes GPU ajánlott, de CPU-n is lefutnak.)*

---

## 3. Teljes útmutató

Ha teljesen tiszta környezetből szeretnéd reprodukálni a projektet, az alábbi sorrendben érdemes haladni:

1. **Repository klónozása és környezet inicializálása:**
   ```bash
   git clone [https://github.com/Gvince04/MoRA_deep_learning_project.git](https://github.com/Gvince04/MoRA_deep_learning_project.git)
   cd MoRA_deep_learning_project
   uv sync
   ```
2. **Alapmodell ellenőrzése (opcionális):**
   Futtasd le a gyökérben található `tutorial.ipynb` notebookot, amely a repóban lévő `pretrained_distilled_model/distilled_MoRA.pth` súlyok működését mutatja be.
3. **Modellek letöltése és embeddingek legenerálása:**
   Indítsd el a JupyterLabot (`uv run jupyter lab`), majd futtasd le az `embeddings/get_embeddings.ipynb` notebookot.
   - Ez letölti a SatCLIP (`satclip-vit16-l40.ckpt`) és GeoCLIP súlyokat (az elavult hivatkozások/csomagverziók miatt frissített letöltési résszel), majd előállítja a downstream feladatokhoz szükséges `.pkl` fájlokat (`distilled_MoRA.pkl`, `satclip.pkl`, `geoclip.pkl`) a `lv6_h3_china.pkl` rácsra.
4. **Saját eredmények megtekintése vagy újrafuttatása (`my_testing/`):**
   - **Gyors ellenőrzés futtatás nélkül:** a kész mérési táblázatok és ábrák közvetlenül megtekinthetők a `my_testing/results/` (valamint klaszteres futás után a `results_10_seed/` és `results_10_seed_fast/`) mappákban.
   - **Teljes újrafuttatás JupyterLabból:** nyisd meg és futtasd végig sorszám szerint a `my_testing/` mappában lévő notebookokat (`Run -> Run All Cells`):
     1. **`01_distilled_MoRA_testing.ipynb`** — Ellenőrzi, hogy a publikus `.pth` fájl a 8000. epochból származik, és teszteli a koordináta-alapú előrejelzést.
     2. **`02_reproduction_multiseed_lgbm.ipynb`** — Lefuttatja a 10 seedes LightGBM benchmarkot mind a 3 modellen és mind a 7 feladaton, majd elmenti a `my_testing/results/lgbm_multiseed_raw.csv` fájlt.
     3. **`03_reproduction_lightning.ipynb`** — Lefuttatja az 5 seedes (`[42, 7, 123, 256, 512]`) PyTorch Lightning `Linear` és `MLP` probe kiértékelést (kizárólag a tanítóhalmazon illesztett `StandardScaler`-rel), elmenti a `my_testing/results/lightning_multiseed_raw.csv` fájlt, és kirajzolja az összehasonlító ábrákat.

*(Minden notebook és szkript hibatűrő CSV-naplózással készült: megszakadás esetén újraindításkor automatikusan a már kész soroktól folytatja a mérést.)*

---

## 4. Futtatás a Deep klaszteren (Slurm konfigurációk)

A 10 seedes neurális kiértékelések (`420` futás = 3 modell × 2 fej × 7 feladat × 10 seed) futtatásához két Slurm konfiguráció található a `my_testing/slurm/` mappában.

### Slurm szkriptek összehasonlítása

| Konfiguráció | Futtatott szkript | Mód | Kért erőforrások / job | Időlimit (`--time`) | Kimeneti mappa |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`run_lightning.sh`** | `scripts/03_reproduction_lightning.py` | Szekvenciális (1 job, mind a 3 modell egymás után, PyTorch Lightning + `DataLoader`) | 1 GPU, 4 CPU, 16 GB RAM | `06:00:00` | `results_10_seed/` |
| **`run_fast_array.sh`** | `scripts/04_reproduction_pytorch_fast.py` | Párhuzamos **Slurm Job Array** (`--array=0-2`: 3 külön job a 3 modellre, VRAM-rezidens natív PyTorch) | 1 GPU, 4 CPU, 16 GB RAM (**× 3 job**) | `00:30:00` | `results_10_seed_fast/` |

*(Mindkét szkript a `dl_2026_fall` fiókot és a klaszter `dl` Conda-környezetét aktiválja.)*

### Slurm fájlok magyarázata

- **`my_testing/slurm/run_lightning.sh` (Baseline — kurzus szerinti Lightning verzió):**
  Egyetlen GPU-n, sorban végigfuttatja mind a 420 tanítást a standard PyTorch Lightning `Trainer` és `DataLoader` segítségével. A kimeneti log a `slurm/mora_lightning_10s-<JOBID>.out` fájlba kerül. Időlimit-túllépés esetén az újraindított job a `lightning_multiseed_raw.csv` alapján automatikusan folytatja a hiányzó seedekkel.
- **`my_testing/slurm/run_fast_array.sh` (Optimalizált — párhuzamos, VRAM-rezidens verzió):**
  A `#SBATCH --array=0-2` direktívával egyszerre 3 független jobot indít: a `SLURM_ARRAY_TASK_ID` (`0`, `1`, `2`) alapján mindegyik job külön `--model` argumentumot kap (`distilled_MoRA`, `satclip`, `geoclip`). A szkript az adathalmazt egyszer felmásolja VRAM-ba (`DataLoader` és Lightning overhead nélkül), és modellenként külön CSV-be ment (`fast_raw_<model>.csv`), így nincs párhuzamos írási ütközés. A logok külön fájlokba íródnak (`slurm/mora_fast-<JOBID>_<TASKID>.out`).

### Használat a klaszteren

```bash
cd ~/projects/mora/my_testing

# Windows/WSL-ből feltöltött .sh fájlok sorvégeinek tisztítása (ha szükséges)
sed -i 's/\r$//' slurm/*.sh

# 1) PyTorch Lightning baseline indítása
sbatch slurm/run_lightning.sh

# 2) Gyorsított, párhuzamos PyTorch Job Array indítása
sbatch slurm/run_fast_array.sh

# Futó jobok és logok követése
squeue --me
tail -f slurm/mora_fast-*.out
```

*(Egyetlen modell lokális teszteléséhez: `uv run python -u scripts/04_reproduction_pytorch_fast.py --model distilled_MoRA`.)*

### A párhuzamos futás eredményeinek összefűzése
Miután a `run_fast_array.sh` mindhárom részfeladata befejeződött, a 3 modell nyers CSV-je egyetlen paranccsal egyesíthető, majd a szkript argumentum nélküli futtatása pár másodperc alatt legenerálja a közös összegzést és az ábrát:

```bash
python -c "import pandas as pd, glob; files = [f for f in sorted(glob.glob('results_10_seed_fast/fast_raw_*.csv')) if not f.endswith('_all.csv')]; pd.concat([pd.read_csv(f) for f in files]).to_csv('results_10_seed_fast/fast_raw_all.csv', index=False)"
python scripts/04_reproduction_pytorch_fast.py
```