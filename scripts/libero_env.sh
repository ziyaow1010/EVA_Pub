# Source before running LIBERO:  source scripts/libero_env.sh
# Uses Mesa llvmpipe EGL (CPU rendering) so it works on nodes without a GPU.
# On a GPU node: unset __EGL_VENDOR_LIBRARY_DIRS to use the NVIDIA EGL vendor.
SPAR_ROOT="$(dirname "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")")"
export SPAR_ROOT
export LIBERO_ENV=${LIBERO_ENV:-/beacon-projects/rnallm/software/miniconda3/envs/libero}
export LIBERO_PY=$LIBERO_ENV/bin/python
export LD_LIBRARY_PATH=$LIBERO_ENV/lib:${LD_LIBRARY_PATH:-}
export __EGL_VENDOR_LIBRARY_DIRS=$LIBERO_ENV/share/glvnd/egl_vendor.d
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONNOUSERSITE=1
export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-$SPAR_ROOT/.libero}
export PYTHONPATH=$SPAR_ROOT/src${PYTHONPATH:+:$PYTHONPATH}
# Batch jobs have no login session: Mesa's software renderer needs a writable runtime dir for its buffers,
# and must not probe GPU devices the job was not granted.
if [ -z "${XDG_RUNTIME_DIR:-}" ] || [ ! -w "${XDG_RUNTIME_DIR}" ]; then
  export XDG_RUNTIME_DIR=/tmp/xdg-runtime-$(id -u)
  mkdir -p -m 700 "$XDG_RUNTIME_DIR"
fi
export LIBGL_ALWAYS_SOFTWARE=1
export EGL_PLATFORM=surfaceless
