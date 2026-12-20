# Vriksha Studios — scan → CNC pipeline

> 🔎 **Find anything** across Vriksha Studios: [master search page](https://github.com/Nakama-Nova/nakamadesk-backend/blob/main/docs/SEARCH.md)  
> Search words for this project: 3D scan, photogrammetry, G-code, CNC, carving, relief, workshop PC

Temple relief scan (photogrammetry mesh) → 3-axis G-code. Python 3.10+ (CI runs 3.12, on Linux and Windows).

This repository has two tools:

- **`vriksha.py`**: the converter, mesh or depth image to G-code. Runs on its own.
- **`workshop_worker.py`**: the workshop-PC worker. It takes scans that staff upload from the phone app ([vriksha-mobile](https://github.com/Nakama-Nova/vriksha-mobile)) to the shop server ([nakamadesk-backend](https://github.com/Nakama-Nova/nakamadesk-backend)), builds the 3D model and G-code, and uploads the result.

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Windows; use .venv/bin on Linux/Mac
.venv/Scripts/python vriksha.py scan.ply --width 600 --max-depth 20 -o panel.nc
```

Open `preview.png` first: it shows what the finish cutter will leave. If the relief is upside down, add `--flip`.

What it does: keeps the biggest mesh piece → auto-orients (thinnest axis = Z) → scales to `--width` mm →
top-down height map → rough pass (flat end mill, `--stepdown` layers, `--allowance` left) → finish pass (ball nose, gouge-free).
G-code frame: X0 Y0 = lower-left, Z0 = top of relief. `--dialect generic|mach3|grbl` (tool-change lines only for now).

**Not for real cutting yet.** Test in air, then foam, then scrap wood. Set feeds/rpm for your machine and tool.

Known limits: 3-axis only (no undercuts); rough pass retracts every run; hole fill is 3 mm; no machine-specific post-processor.
Test: `pytest` (synthetic dome, random orientation).

## From a single photo (approximate)
```bash
pip install torch transformers          # optional, ~1 GB; downloads a ~100 MB depth model on first run
python photo_to_depth.py figure.jpg figure_depth.png
python vriksha.py figure_depth.png --width 150 --max-depth 12 --floor 0.3
```
A model guesses the depth: relative, front face only, not true to scale. Raise `--floor` to flatten more of the background.
For accurate geometry use a photogrammetry mesh instead.

## Workshop worker (photos or video -> 3D model -> G-code, automatically)

`workshop_worker.py` runs on a workshop PC (any PC; a GPU is only needed for full 3D). It signs in to the Vriksha server as the owner or an
artisan account, takes the oldest uploaded scan, builds a 3D model, exports `.glb .stl .obj .ply`,
makes `.nc` G-code and a preview when the scan asked for it, uploads everything and finishes the job.
Restoration scans end up as private files on the restoration project (owner and artisans only).

```bash
pip install -r requirements.txt
python workshop_worker.py --url https://your-server --user workshop-pc          # keeps running, checks every 30 s
python workshop_worker.py --url https://your-server --user workshop-pc --once   # one pass, then stops
```

Other options: `--worker NAME` (a name for this PC, default `workshop-pc`), `--work-dir DIR` (scratch space, default a `vriksha-worker` folder in the system temp), `--keep` (keep each job's working files), `--colmap` / `--ffmpeg` (tool paths), `--mode auto|full|relief`. `--url` and `--user` can also come from the `VRIKSHA_URL` and `VRIKSHA_USER` environment variables.

First create the sign-in in the desktop app: Staff, Add staff, role **Artisan (restoration)** (or use the
owner). A manager cannot run restoration scans. The worker asks for the password when it starts; just type
it there (nothing shows as you type). Do not paste it into chat or a file. If you prefer an environment
variable, the syntax depends on the shell: `set VRIKSHA_PASSWORD=...` in cmd, `$env:VRIKSHA_PASSWORD='...'` in
PowerShell, `export VRIKSHA_PASSWORD='...'` in Git Bash (single quotes: a `!` in double quotes or unquoted
is expanded by bash history).

The worker looks at the PC it runs on and builds what that PC can. It checks again on every pass, so
installing a tool or driver while it runs is noticed. A scan it cannot build is **left waiting** (never
failed) for a PC that can.

| Scan shape | What it is | Needs on the PC |
|---|---|---|
| **Flat carving** (`relief`) | A flat or shallow carving read from **one straight-on photo**; if several are sent the sharpest is used. A depth model works out the relief; you get `.glb .stl .obj .ply`, a depth picture and, if asked, G-code. | Any PC, no GPU: `pip install -r requirements-relief.txt` (torch and transformers, about 1 GB, plus a ~100 MB model on the first run). A few minutes on a normal CPU (the photo is read whole and as four overlapping crops, to keep fine carved detail). |
| **Full 3D object** (`full`) | Photos (8 or more) or a video walked all the way around. COLMAP builds a true 3D mesh. | **COLMAP with CUDA** and an **NVIDIA GPU**; for video also **ffmpeg**. Pass `--colmap` / `--ffmpeg` if they are not on PATH. |

When it starts it prints which of the two this PC can do. `--mode relief` or `--mode full` forces one.
The full route calls
`colmap automatic_reconstructor --data_type individual --quality low|medium|high --dense 1 --mesher poisson`
and reads `dense/0/meshed-poisson.ply`; if your COLMAP build words an option differently, run
`colmap automatic_reconstructor -h` and adjust `colmap_command()`.

The flat-carving depth is a model's guess: relative, front face only, no undercuts, and its size comes from the
real width entered on the scan (without one the model is marked "size not set"). Use the full route when the
true shape matters.

**A marked area of a photo.** A flat-carving scan can carry `params.crop`: four corners (clockwise from the
top-left) and, optionally, an outline, marked on one photo in the Lab editor. The worker straightens the four
corners into a rectangle (so a slanted shot of a headboard reads like a straight-on one), enlarges small areas to
at least 1500 px (the depth model reads a repeating pattern such as a tufted lattice as a blur when it is small),
reads the depth, takes out the slope the slanted photo adds, and, with an outline, makes everything outside it
background and transparent in the picture, so a shaped crown keeps its shape. The shape of the area comes from the
real width and height entered, else from the corners. Check the depth in millimetres on scrap before cutting.

- The widest side of the model is set to the real width entered on the scan (mm). G-code needs that width.
- A model larger than the server accepts is simplified, the same way for every format, until each file fits.
- A failed job reports why on the scan (for example "too few overlapping photos") so it can be retaken.
- The worker renews its claim while COLMAP runs; if the PC dies, the server gives the job to another try (3 in all).
- `pytest test_worker.py` runs the whole job with a fake server and a synthetic mesh (no GPU needed).

### Training the depth model on your own carvings

The depth model is a general one; it can be tuned on your own carvings so it reads *their* fine detail better.
It learns from **pairs**: a straight-on photo and the **true depth of that same view**. Put them in one folder:

```
pairs/
  ganesha.jpg          ganesha.depth.png    <- 16-bit grey, white = nearest, same view as the photo
  lotus-panel.jpg      lotus-panel.depth.png
```

True depth can come from anything accurate that is lined up with the photo (a structured-light or LiDAR scan,
or a mesh rendered from the photo's own camera pose). A depth map from the model itself teaches it nothing.
Aim for 100+ pairs, varied in stone, wood, lighting and carving style. Then:

```bash
python train_depth.py pairs/ --out depth-tuned          # CPU works (slow); an NVIDIA GPU is much faster
$env:VRIKSHA_DEPTH_MODEL='depth-tuned'                  # PowerShell; use `set` in cmd, `export` in bash
python workshop_worker.py --url https://your-server --user workshop-pc
```

One pair in ten is held out. The tuned model is saved **only if it beats the original on those held-out pairs**;
otherwise the script says so and nothing changes. Keep the tuned folder with the machine that runs the worker.

### Keep little, make files when asked

A flat carving keeps only small files: the picture, a light `.glb` for the 3D view and its **depth map** (`depth`, 16-bit grey PNG, the master).
STL, OBJ, PLY, GLB and CNC G-code are made **when someone asks** (the Lab's "Get files" buttons under a finished scan): the server queues a job with
`shape: export` whose only input is that depth map, and this worker builds just the files asked for, at the real width given. Update the **server first**,
then this worker (the server must know the `depth` file kind before a worker uploads one).

The **CAD folder** (`outputs: ["cad"]`) is one zip for a designer, made by `cad_pack.py`: `model.stl` and `model.obj`, `outline.dxf` and `outline.svg` (the outline of the carved area in millimetres,
traced from the depth map), `depth-map.png` and a plain `README.txt`. The server must know the `cad` file kind first.

Template suggestions (`shape: suggest`) guess a matching furniture template from a photo when requested by the server.

## Video to 3D on a free Colab GPU

`colab/video_to_3d_colab.ipynb` (upload it in Colab, set the runtime to a T4 GPU, run the cells top to bottom) turns a video into a point cloud, keeps
**only the piece** (the wall and floor are dropped by point density, with a before/after picture), stands it upright, sets its **real size** from
`REAL_HEIGHT_MM`, and exports `model.glb`, `model.stl` and a **front-view depth map** (`figure_depth.png`, white = nearest) that `vriksha.py` cuts from.
The printed carving command has the real width and depth filled in. For a flat or half-round carving film a slow arc about 60 degrees each side,
with a patterned cloth behind and a ruler beside the piece. Its crop and depth-map steps were run on a real scan here; the COLMAP and Poisson steps
need Colab's GPU libraries and were not.

## Run it by itself (Windows)

The worker has to run on a workshop PC: the full 3D route needs that PC's NVIDIA GPU and COLMAP, and flat carvings need a ~1 GB depth model, so it cannot run on Vercel (short-lived functions, no GPU). Instead make the PC start it for you:

```powershell
# once, in this folder
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-relief.txt   # drop the second file if flat carvings are not wanted
.venv\Scripts\python workshop_worker.py --url https://api.vrikshastudios.com --user workshop-pc --save-password
.\install-autostart.ps1 -Url https://api.vrikshastudios.com -User workshop-pc
```

- `--save-password` asks for the password (nothing shows as you type), signs in to check it, and keeps it in the **Windows Credential Manager** under your Windows user. It is never written to a file, a script or the scheduled task. A wrong password is not saved. `--forget-password` removes it.
- `install-autostart.ps1` registers a scheduled task "Vriksha Scan Worker": it starts when this Windows user signs in, runs hidden, restarts a minute after a crash, and never runs two copies. `.\install-autostart.ps1 -Remove` undoes it; `-DryRun` shows what it would do.
- **Which account decides what the worker may process** (the server checks this, not the worker): an **owner** account can process everything; a **manager** account only product scans (furniture and other products); an **artisan** account only restoration and sculpture scans. So a PC that should do furniture carvings needs an owner or manager account, and one for temple restorations an owner or artisan account. Give the worker its own login (for example `workshop-pc`), not a person's.
- The log is `%LOCALAPPDATA%\VrikshaScan\worker.log` (about 1 MB, three older files kept). Status: `Get-ScheduledTask -TaskName 'Vriksha Scan Worker' | Get-ScheduledTaskInfo`.
- Set the PC to sign in by itself after a restart and not to sleep while plugged in; while it is asleep or signed out, scans just wait.
- `--unattended` (what the task uses) never asks for a password, keeps trying to sign in if the network is not up yet, and keeps going after an unexpected error. If the password was changed or the account is locked or switched off, it tries again only once an hour: the server locks an account after 5 failed sign-ins in 15 minutes, and that lock would also stop the same person using the desktop app. After changing the account's password, run `--save-password` again.

## Tests and CI

`python -m pytest` runs `test_vriksha.py` (the converter, on a synthetic dome) and `test_worker.py`. CI (`.github/workflows/ci.yml`) does the same on Linux and Windows, plus flake8 for syntax errors and undefined names only. COLMAP itself is not tested in CI.

## Licence

Proprietary software. Copyright (c) 2026 Nakama Nova, all rights reserved. It may not be copied, modified or shared; see `LICENSE`.
