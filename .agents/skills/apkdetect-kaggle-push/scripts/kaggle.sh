#!/usr/bin/env bash
# One entry point for apkdetect Kaggle work. Run inside the Conda env from environment.yml.
#   kaggle.sh slots   <owner> ...            free GPU/CPU slots
#   kaggle.sh push    <owner> <folder> [..]  guarded push, extra flags go to `kaggle kernels push`
#   kaggle.sh status  [owner/slug/version]   named refs, or every open kernel
#   kaggle.sh collect <name> ...             pull outputs named in kernel_refs.json into $APKDETECT_ROOT
#   kaggle.sh as      <owner> <args> ...     any other kaggle command as that account
set -euo pipefail
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
command=${1:-help}
shift || true
case $command in
    slots) python "$S/kernel_registry.py" slots --refresh --owner "$@" ;;
    push)
        owner=$1 folder=$2
        shift 2
        KAGGLE_KERNEL_TAG=${KAGGLE_KERNEL_TAG:-apkdetect:$(basename "$folder")} \
            python "$S/kaggle_as.py" "$owner" -- kaggle kernels push -p "$folder" "$@"
        ;;
    status)
        if (($#)); then python "$S/kernel_registry.py" status "$@"; else python "$S/kernel_registry.py" active --refresh; fi
        ;;
    collect) python "$S/collect_xai_v2.py" "$@" ;;
    as)
        owner=$1
        shift
        python "$S/kaggle_as.py" "$owner" -- kaggle "$@"
        ;;
    *) sed -n '2,8p' "${BASH_SOURCE[0]}" ;;
esac
