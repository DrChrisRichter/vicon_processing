import numpy as np
from scipy.stats import pearsonr, linregress
from viconnexusapi import ViconNexus


# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def _get_trajectory(vicon, subject, target_names):
    """
    Pulls a 3D trajectory from Vicon Nexus, returning the first matching label.
    Missing frames are masked as NaN.
    """
    for name in target_names:
        try:
            x, y, z, e = vicon.GetTrajectory(subject, name)
            arr = np.column_stack((x, y, z))
            exists = np.array(e, dtype=bool)
            arr[~exists] = np.nan
            return arr
        except Exception:
            continue
    return None


def _calc_ap_offset_mm(prox_joint, dist_joint, wand_marker, forward_vec):
    """
    Calculates the mean Anterior/Posterior offset (in mm) of a wand marker
    relative to the anatomical line connecting proximal and distal joint centers.
    Positive = Anterior to bone line | Negative = Posterior to bone line.
    """
    valid = (
            ~np.isnan(prox_joint[:, 0]) &
            ~np.isnan(dist_joint[:, 0]) &
            ~np.isnan(wand_marker[:, 0]) &
            ~np.isnan(forward_vec[:, 0])
    )
    if np.sum(valid) < 10:
        return np.nan

    p = prox_joint[valid]
    d = dist_joint[valid]
    w = wand_marker[valid]
    f = forward_vec[valid]

    # Vector along the bone segment (Proximal -> Distal)
    bone_vec = d - p
    bone_len_sq = np.sum(bone_vec ** 2, axis=1, keepdims=True)

    # Project wand marker onto the bone line
    t = np.sum((w - p) * bone_vec, axis=1, keepdims=True) / bone_len_sq
    closest_pt = p + t * bone_vec

    # Offset vector from bone line to marker, projected onto pelvis forward axis
    offset_vec = w - closest_pt
    ap_offsets = np.sum(offset_vec * f, axis=1)

    return float(np.median(ap_offsets))


# ---------------------------------------------------------
# Main Live-Capture QA Function
# ---------------------------------------------------------
def run_live_capture_qa(crosstalk_thresh_deg=5.0, rot_rom_thresh_deg=20.0, wand_thresh_mm=5.0):
    """
    Runs real-time kinematic cross-talk and 3D marker alignment diagnostics
    on the active Vicon Nexus trial.

    :param crosstalk_thresh_deg: Max acceptable knee flexion-valgus axis error (degrees).
    :param rot_rom_thresh_deg: Max acceptable knee transverse rotation ROM (degrees).
    :param wand_thresh_mm: Max acceptable A/P offset of THI/TIB markers from bone line (mm).
    """
    vicon = ViconNexus.ViconNexus()
    subjects = vicon.GetSubjectNames()
    if not subjects:
        print("Error: No active subject found in Nexus.")
        return
    subject = subjects[0]

    # 1. Build Pelvis Forward Unit Vector (for Anterior/Posterior direction)
    lasi = _get_trajectory(vicon, subject, ['LASI'])
    rasi = _get_trajectory(vicon, subject, ['RASI'])
    lpsi = _get_trajectory(vicon, subject, ['LPSI', 'SACR'])
    rpsi = _get_trajectory(vicon, subject, ['RPSI', 'SACR'])

    if any(m is None for m in [lasi, rasi, lpsi, rpsi]):
        print("Error: Missing pelvic markers (LASI/RASI/LPSI/RPSI) for reference frame.")
        return

    mid_asis = (lasi + rasi) / 2.0
    mid_psis = (lpsi + rpsi) / 2.0
    fwd_raw = mid_asis - mid_psis
    fwd_norm = fwd_raw / np.linalg.norm(fwd_raw, axis=1, keepdims=True)

    print("==========================================================")
    print(f"   LIVE CAPTURE QA REPORT  |  Subject: {subject}")
    print("==========================================================")

    for side, prefix in [('LEFT', 'L'), ('RIGHT', 'R')]:
        print(f"\n--- {side} LIMB ---")

        # --- A. KINEMATIC CHECKS (Cross-Talk & Rotation ROM) ---
        knee_ang = _get_trajectory(vicon, subject, [f'{prefix}KneeAngles'])
        if knee_ang is not None:
            flex = knee_ang[:, 0]
            valgus = knee_ang[:, 1]
            rot = knee_ang[:, 2]

            valid = ~np.isnan(flex) & (flex != 0.0)
            swing_mask = valid & (flex > 30.0)

            if np.sum(swing_mask) >= 10:
                slope, _, _, _, _ = linregress(flex[swing_mask], valgus[swing_mask])
                err_deg = np.degrees(np.arctan(slope))
                r_val, _ = pearsonr(flex[swing_mask], valgus[swing_mask])
                ct_status = "PASS" if abs(err_deg) <= crosstalk_thresh_deg else "FAIL"
                print(f"  [Cross-Talk] Swing Axis Error : {err_deg:+.1f}° (r={r_val:.2f}) -> {ct_status}")
            else:
                print("  [Cross-Talk] Insufficient swing frames (>30° flexion).")

            if np.sum(valid) >= 10:
                rot_rom = np.max(rot[valid]) - np.min(rot[valid])
                rot_status = "PASS" if rot_rom <= rot_rom_thresh_deg else "FAIL"
                print(
                    f"  [Rotation]   Knee Rot ROM     : {rot_rom:.1f}° (Limit <{rot_rom_thresh_deg}°) -> {rot_status}")
        else:
            print("  [Kinematics] KneeAngles not found. Run CGM2/PiG first.")

        # --- B. 3D MARKER ALIGNMENT CHECKS (Actionable Millimeters) ---
        hip = _get_trajectory(vicon, subject, [f'{prefix}Hip', f'{prefix}HJC'])
        knee = _get_trajectory(vicon, subject, [f'{prefix}Knee', f'{prefix}KJC'])
        ankle = _get_trajectory(vicon, subject, [f'{prefix}Ankle', f'{prefix}AJC'])
        thi = _get_trajectory(vicon, subject, [f'{prefix}THI'])
        tib = _get_trajectory(vicon, subject, [f'{prefix}TIB'])

        if all(x is not None for x in [hip, knee, thi]):
            thi_offset = _calc_ap_offset_mm(hip, knee, thi, fwd_norm)
            if abs(thi_offset) > wand_thresh_mm:
                pos_str = "ANTERIOR" if thi_offset > 0 else "POSTERIOR"
                fix_str = "POSTERIORLY" if thi_offset > 0 else "ANTERIORLY"
                print(f"  [Thigh Wand] {prefix}THI is {abs(thi_offset):.1f} mm {pos_str} -> Move {fix_str}")
            else:
                print(f"  [Thigh Wand] {prefix}THI aligned ({thi_offset:+.1f} mm) -> OK")

        if all(x is not None for x in [knee, ankle, tib]):
            tib_offset = _calc_ap_offset_mm(knee, ankle, tib, fwd_norm)
            if abs(tib_offset) > wand_thresh_mm:
                pos_str = "ANTERIOR" if tib_offset > 0 else "POSTERIOR"
                fix_str = "POSTERIORLY" if tib_offset > 0 else "ANTERIORLY"
                print(f"  [Shank Wand] {prefix}TIB is {abs(tib_offset):.1f} mm {pos_str} -> Move {fix_str}")
            else:
                print(f"  [Shank Wand] {prefix}TIB aligned ({tib_offset:+.1f} mm) -> OK")

    print("\n==========================================================")


# ---------------------------------------------------------
# Execution Entry Point
# ---------------------------------------------------------
if __name__ == "__main__":
    run_live_capture_qa(crosstalk_thresh_deg=5.0, rot_rom_thresh_deg=20.0, wand_thresh_mm=5.0)