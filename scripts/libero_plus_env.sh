# Source instead of libero_env.sh to run on LIBERO-plus (its fork of the `libero` package replaces the official one).
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/libero_env.sh"
export LIBERO_CONFIG_PATH=$SPAR_ROOT/third_party/.libero_plus
export PYTHONPATH=$SPAR_ROOT/third_party/LIBERO-plus:$PYTHONPATH
