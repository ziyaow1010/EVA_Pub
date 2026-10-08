# Source instead of libero_env.sh for the LIBERO-PRO appearance perturbation (<suite>_object): those tasks use recoloured
# and rescaled objects that exist only in LIBERO-PRO's fork of the `libero` package and its assets. The other
# LIBERO-PRO perturbations (swap, task, lan) run on the official package.
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/libero_env.sh"
export LIBERO_CONFIG_PATH=$SPAR_ROOT/third_party/.libero_pro
export PYTHONPATH=$SPAR_ROOT/third_party/LIBERO-PRO:$PYTHONPATH
