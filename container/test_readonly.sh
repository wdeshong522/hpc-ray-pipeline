#!/bin/bash
# Run on a Wahab GPU node: apptainer, unprivileged, nothing from the host home, root filesystem read-only.
#   srun -A odu -p timed-gpu --gres=gpu:1 -c 4 -t 15 container/test_readonly.sh hpc.sif
set -uo pipefail
SIF=${1:?usage: test_readonly.sh path/to/hpc.sif}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/ro_test.XXXXXX")
RUN="apptainer exec --nv --containall --cleanenv --no-home --bind $WORK:/scratch --env TMPDIR=/scratch,HOME=/scratch $SIF"
fail=0

$RUN /opt/venvs/train/bin/python /opt/verify_env.py train --gpu || fail=1
$RUN /opt/venvs/serve/bin/python /opt/verify_env.py serve --gpu || fail=1

if $RUN touch /opt/should_not_exist 2>/dev/null; then
    echo "FAIL: root filesystem is writable"; fail=1
else
    echo "ok: root filesystem is read-only"
fi
if $RUN touch /scratch/should_exist; then
    echo "ok: mounted scratch is writable"
else
    echo "FAIL: scratch not writable"; fail=1
fi
echo "uid inside: $($RUN id -u) (host: $(id -u))"
rm -rf "$WORK"
exit $fail
