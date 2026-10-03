# Setup (Beacon cluster, verified 2026-10-03)

- Conda env: `/beacon-projects/rnallm/software/miniconda3/envs/libero`, with python 3.8.13, robosuite 1.4.0, mujoco 2.3.7,
  bddl 1.0.1, gym 0.25.2, torch 1.13.1 (CPU, used only by `torch.load` for LIBERO init states) and opencv-python-headless 4.6.
- LIBERO: `bash scripts/setup_libero.sh` clones the official repo into `third_party/LIBERO` (tested at commit `8f1084e`), installs it with `pip install -e --no-deps`, and writes `.libero/config.yaml`.
  The assets ship with the repo. No dataset download is needed because we use no demonstrations.
- LIBERO config: `.libero/config.yaml` inside the repo, selected via `LIBERO_CONFIG_PATH`. Without it, the first import calls `input()` and hangs.
- Rendering: the login node `ihccs050v` has no GPU. `scripts/libero_env.sh` uses Mesa llvmpipe through EGL
  (conda-forge `mesalib`, `libegl`, `libgl`, `libopengl`). conda-forge Mesa ≥25 no longer ships OSMesa.
  On a GPU node, `unset __EGL_VENDOR_LIBRARY_DIRS` to use NVIDIA EGL.
- Known harmless noise: when the process exits, robosuite prints `EGLError ... eglDestroyContext`.
- robosuite pulls in `opencv-python`, which needs a system libGL. Replace it with `opencv-python-headless`.
- Packages the LIBERO env needs beyond LIBERO's requirements: `termcolor h5py imageio tqdm`, CPU `torch==1.13.1`, and `anthropic` for the API planner.
- The Claude Code planner calls the CLI with a local-disk working directory (`agent.planner.local_work_dir`); with an NFS working directory the CLI hangs.
