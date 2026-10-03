# Source before running LIBERO: CPU (Mesa llvmpipe EGL) rendering works on nodes without a GPU.
# On GPU nodes, unset __EGL_VENDOR_LIBRARY_DIRS to use the NVIDIA EGL vendor instead.
export LIBERO_PY=/beacon-projects/rnallm/software/miniconda3/envs/libero/bin/python
export LD_LIBRARY_PATH=/beacon-projects/rnallm/software/miniconda3/envs/libero/lib:${LD_LIBRARY_PATH:-}
export __EGL_VENDOR_LIBRARY_DIRS=/beacon-projects/rnallm/software/miniconda3/envs/libero/share/glvnd/egl_vendor.d
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONNOUSERSITE=1
export LIBERO_CONFIG_PATH=/beacon-homes/ziyaow/robot_agent/.libero
export PYTHONPATH=/beacon-homes/ziyaow/robot_agent/src
