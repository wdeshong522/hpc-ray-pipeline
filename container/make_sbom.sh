#!/bin/bash
# Write an SBOM for a built image. Needs syft (https://github.com/anchore/syft).
#   container/make_sbom.sh <registry>/hpc-ray-pipeline:<version>
set -euo pipefail
IMAGE=${1:?usage: make_sbom.sh image:tag}
OUT=${2:-sbom}
mkdir -p "$OUT"
syft "$IMAGE" -o spdx-json="$OUT/sbom.spdx.json" -o cyclonedx-json="$OUT/sbom.cdx.json"
ls -l "$OUT"
