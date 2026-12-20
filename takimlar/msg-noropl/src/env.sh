set -eo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -f /opt/t3-edgeai-env/bin/activate ]]; then source /opt/t3-edgeai-env/bin/activate
elif [[ -f /opt/t3-edgeai-env ]]; then source /opt/t3-edgeai-env; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TIDL_RT_PERFSTATS=0
export NOROPL_CAMERA="${NOROPL_CAMERA:-/dev/video2}"
