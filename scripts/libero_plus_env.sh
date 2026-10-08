# Source instead of libero_env.sh to run on LIBERO-plus (its fork of the `libero` package replaces the official one).
# Its own conda env: a clone of the LIBERO env plus ImageMagick (wand) and scikit-image, which the fork needs for the
# sensor-noise perturbations. Assets: the LIBERO-plus assets.zip unpacked to third_party/LIBERO-plus-assets.
export LIBERO_ENV=${LIBERO_PLUS_ENV:-/beacon-projects/rnallm/software/miniconda3/envs/libero_plus}
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/libero_env.sh"
export LIBERO_CONFIG_PATH=$SPAR_ROOT/third_party/.libero_plus
export MAGICK_HOME=$LIBERO_ENV
export PYTHONPATH=$SPAR_ROOT/third_party/LIBERO-plus:$PYTHONPATH
