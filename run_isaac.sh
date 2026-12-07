#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
isaac_root="${ISAAC_PATH:-/home/neaf6000pro/isaacsim}"
# These control loops use small matrices; a large BLAS thread pool makes each
# waypoint slower. PhysX keeps its independent native worker pool.
export OPENBLAS_NUM_THREADS="${ISAAC_BLAS_THREADS:-1}"
export MKL_NUM_THREADS="${ISAAC_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${ISAAC_BLAS_THREADS:-1}"
case "${1:-edge}" in
    fabric) entry="$project_root/isaac_sim/lrbo_eye_to_hand/run_fabric_slide.py" ;;
    so101-ur5e-approach-contact|so101-ur5e-random-contact)
        entry="$project_root/isaac_sim/lrbo_eye_to_hand/run_so101_fabric.py"
        export SO101_WITH_UR5E=1 SO101_APPROACH_PREVIEW=1 SO101_APPROACH_RECORD=1 SO101_TOOL_CONTACT=1
        if [[ "$1" == so101-ur5e-random-contact ]]; then
            export SO101_RANDOM_UR5E=1
        fi
        ;;
    so101-ur5e-approach)
        entry="$project_root/isaac_sim/lrbo_eye_to_hand/run_so101_fabric.py"
        export SO101_WITH_UR5E=1 SO101_APPROACH_PREVIEW=1
        ;;
    so101-ur5e-contact)
        entry="$project_root/isaac_sim/lrbo_eye_to_hand/run_so101_fabric.py"
        export SO101_WITH_UR5E=1 SO101_TOOL_CONTACT=1
        ;;
    so101-ur5e)
        entry="$project_root/isaac_sim/lrbo_eye_to_hand/run_so101_fabric.py"
        export SO101_WITH_UR5E=1
        ;;
    so101) entry="$project_root/isaac_sim/lrbo_eye_to_hand/run_so101_fabric.py" ;;
    fabric-so101)
        entry="$project_root/isaac_sim/lrbo_eye_to_hand/run_fabric_slide.py"
        export FABRIC_SO101=1 FABRIC_DEFORMABLE="${FABRIC_DEFORMABLE:-0}"
        ;;
    cloth-check) entry="$project_root/isaac_sim/lrbo_eye_to_hand/check_cloth_physics.py" ;;
    paper) entry="$project_root/isaac_sim/lrbo_eye_to_hand/run_paper_slide.py" ;;
    edge) entry="$project_root/isaac_sim/lrbo_eye_to_hand/run_lrbo_cube_edge.py" ;;
    opencv) entry="$project_root/isaac_sim/ur5e_camera_scene_charuco_calibration.py" ;;
    lrbo) entry="$project_root/isaac_sim/lrbo_eye_to_hand/run_lrbo_isaac.py" ;;
    *) echo "Usage: $0 [fabric|fabric-so101|so101|so101-ur5e|so101-ur5e-contact|so101-ur5e-approach|so101-ur5e-approach-contact|so101-ur5e-random-contact|cloth-check|paper|edge|opencv|lrbo]" >&2; exit 2 ;;
esac
if [[ ! -x "$isaac_root/python.sh" ]]; then
    echo "Isaac python.sh not found: $isaac_root; set ISAAC_PATH" >&2
    exit 1
fi
# Use NVIDIA Vulkan only on this NVIDIA + AMD workstation.
if [[ -f /usr/share/vulkan/icd.d/nvidia_icd.json && -z "${VK_ICD_FILENAMES:-}" ]]; then
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
fi
kit_state_root="${ISAAC_STATE_ROOT:-$project_root/.local/isaac_kit}"
mkdir -p "$project_root/logs" "$kit_state_root"
run_log="$project_root/logs/isaac_$(date +%Y%m%d_%H%M%S).log"
echo "Entry: $entry"
echo "Log: $run_log"
# Let Isaac's own setup scripts build its native/Python paths. No ROS is used.
cd "$isaac_root"
env -u PYTHONPATH -u PYTHONHOME -u PYTHONEXE -u LD_LIBRARY_PATH -u LD_PRELOAD \
    -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_SHLVL \
    "$isaac_root/python.sh" --no-ros-env "$entry" --portable-root "$kit_state_root" 2>&1 | tee "$run_log"
