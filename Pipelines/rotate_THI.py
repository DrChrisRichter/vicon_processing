import numpy as np
from viconnexusapi import ViconNexus

# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def _get_trajectory(vicon, subject, name):
    """Pulls the first matching trajectory from Nexus, masking missing frames as NaN."""
    if 'HJC' in name or 'KJC' in name or 'AJC' in name or '_orig' in name:
        try:
            (x, y, z), e = vicon.GetModelOutput(subject, name)
        except ValueError:
            return ([], [])
    else:
        x, y, z, e = vicon.GetTrajectory(subject, name)

    arr = np.column_stack((x, y, z))
    exists = np.array(e, dtype=bool)
    arr[~exists] = np.nan
    return arr, exists


def _rotate_points_around_axis(points, origin, axis_unit, angle_deg):
    """
    Rotates 3D points around an arbitrary 3D axis (Rodrigues' rotation formula).
    """
    theta = np.radians(angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    v = points - origin
    cross_uv = np.cross(axis_unit, v)
    dot_uv = np.sum(axis_unit * v, axis=1, keepdims=True)

    v_rot = v * cos_t + cross_uv * sin_t + axis_unit * dot_uv * (1.0 - cos_t)
    return origin + v_rot

def _push_trajectory(vicon, subject, marker_name, arr, exists_mask):
    """Cleans NaNs and pushes a 3D trajectory back into Vicon Nexus."""
    valid_mask = exists_mask & ~np.isnan(arr[:, 0])
    x_out = np.where(valid_mask, arr[:, 0], 0.0)
    y_out = np.where(valid_mask, arr[:, 1], 0.0)
    z_out = np.where(valid_mask, arr[:, 2], 0.0)

    vicon.SetTrajectory(
        subject,
        marker_name,
        [float(v) for v in x_out],
        [float(v) for v in y_out],
        [float(v) for v in z_out],
        [bool(v) for v in valid_mask]
    )

def _save_as_model_output(vicon, subject, output_name, arr, exists_mask, group='Modeled Markers'):
    """Saves a 3D trajectory as a Model Output in Vicon Nexus."""
    valid_mask = exists_mask & ~np.isnan(arr[:, 0])
    x_out = [float(v) for v in np.where(valid_mask, arr[:, 0], 0.0)]
    y_out = [float(v) for v in np.where(valid_mask, arr[:, 1], 0.0)]
    z_out = [float(v) for v in np.where(valid_mask, arr[:, 2], 0.0)]

    vicon.CreateModelOutput(
        subject,
        output_name,
        group,
        ['X', 'Y', 'Z'],
        ['Length', 'Length', 'Length']
    )
    vicon.SetModelOutput(
        subject,
        output_name,
        [x_out, y_out, z_out],
        [bool(v) for v in valid_mask]
    )

# ---------------------------------------------------------
# Main Static Trial Correction Function
# ---------------------------------------------------------
def rotate_thigh_marker_sdk(side='L', correction_deg=0.0):
    """
    Saves a backup of the original LTHI/RTHI marker as a Modeled Marker (*_orig),
    then rotates the active marker around the Hip-to-Knee axis in the Static trial.

    :param side: 'L' for Left thigh, 'R' for Right thigh.
    :param correction_deg: Rotation angle in degrees (from your walking cross-talk script).
    """
    vicon = ViconNexus.ViconNexus()
    subjects = vicon.GetSubjectNames()
    if not subjects:
        print("Error: No active subject found in Nexus.")
        return
    subject = subjects[0]

    prefix = side.upper()
    thi_name = f"{prefix}THI"
    backup_name = f"{thi_name}_orig"

    # 1. Load Hip, Knee, and Thigh Wand trajectories from the Static trial
    hip, _ = _get_trajectory(vicon, subject, f"{prefix}HJC")
    knee, _ = _get_trajectory(vicon, subject, f"{prefix}KJC")
    thi, thi_exists = _get_trajectory(vicon, subject, thi_name)

    if any(x is None for x in [hip, knee, thi]):
        print(f"Error: Missing {prefix}HJC, {prefix}KJC, or {thi_name}. Run CGM2 Calibration once first.")
        return

    # 2. Save backup of original marker (only if backup does not already exist)
    orig_discovered = False
    existing_backup, _ = _get_trajectory(vicon, subject, backup_name)
    if len(existing_backup) != 0:
        orig_discovered = True
        thi, thi_exists = existing_backup, _
        print(f"Backup '{backup_name}' already exists. Keeping original backup untouched.")

    # 3. Compute the Hip-to-Knee unit axis vector for each frame
    axis_vec = knee - hip
    axis_norm = np.linalg.norm(axis_vec, axis=1, keepdims=True)
    axis_unit = axis_vec / axis_norm

    # 4. Rotate the THI marker around the Hip-Knee axis
    thi_rotated = _rotate_points_around_axis(thi, hip, axis_unit, correction_deg)

    # 5. Push rotated trajectory to the active THI marker
    if not orig_discovered:
        _save_as_model_output(vicon, subject, backup_name, thi, thi_exists)
    _push_trajectory(vicon, subject, thi_name, thi_rotated, thi_exists)

    print(f"Rotated {thi_name} by {correction_deg:+.2f}° around the {prefix}Hip-{prefix}Knee axis.")
    print("Next: Re-run 'CGM2 - Calibration' on this static trial, then 'CGM2 - Fitting' on your walking trials.")

def rotate_shank_marker_sdk(side='L', correction_deg=0.0):
    """
    Saves a backup of the original LTHI/RTHI marker as a Modeled Marker (*_orig),
    then rotates the active marker around the Hip-to-Knee axis in the Static trial.

    :param side: 'L' for Left thigh, 'R' for Right thigh.
    :param correction_deg: Rotation angle in degrees (from your walking cross-talk script).
    """
    vicon = ViconNexus.ViconNexus()
    subjects = vicon.GetSubjectNames()
    if not subjects:
        print("Error: No active subject found in Nexus.")
        return
    subject = subjects[0]

    prefix = side.upper()
    tib_name = f"{prefix}TIB"
    backup_name = f"{tib_name}_orig"

    # 1. Load Hip, Knee, and Thigh Wand trajectories from the Static trial
    knee, _ = _get_trajectory(vicon, subject, f"{prefix}KJC")
    ankle, _ = _get_trajectory(vicon, subject, f"{prefix}AJC")
    tib, tib_exists = _get_trajectory(vicon, subject, tib_name)

    if any(x is None for x in [knee, ankle, tib]):
        print(f"Error: Missing {prefix}KJC, {prefix}AJC, or {tib_name}. Run CGM2 Calibration once first.")
        return

    # 2. Save backup of original marker (only if backup does not already exist)
    orig_discovered = False
    existing_backup, _ = _get_trajectory(vicon, subject, backup_name)
    if len(existing_backup) != 0:
        orig_discovered = True
        tib, tib_exists = existing_backup, _
        print(f"Backup '{backup_name}' already exists. Keeping original backup untouched.")

    # 3. Compute the Hip-to-Knee unit axis vector for each frame
    axis_vec = ankle - knee
    axis_norm = np.linalg.norm(axis_vec, axis=1, keepdims=True)
    axis_unit = axis_vec / axis_norm

    # 4. Rotate the THI marker around the Hip-Knee axis
    tib_rotated = _rotate_points_around_axis(tib, knee, axis_unit, correction_deg)

    # 5. Push rotated trajectory to the active THI marker
    if not orig_discovered:
        _save_as_model_output(vicon, subject, backup_name, tib, tib_exists)
    _push_trajectory(vicon, subject, tib_name, tib_rotated, tib_exists)

    print(f"Rotated {tib_name} by {correction_deg:+.2f}° around the {prefix}Knee-{prefix}Shank axis.")
    print("Next: Re-run 'CGM2 - Calibration' on this static trial, then 'CGM2 - Fitting' on your walking trials.")

# ---------------------------------------------------------
# Execution Entry Point
# ---------------------------------------------------------
if __name__ == "__main__":

    shank_rotation = True
    left_rotation = 7.9 # need to be inverted
    right_rotation = -1.8

    if not shank_rotation:

        rotate_thigh_marker_sdk(side='L', correction_deg= left_rotation) # need to be inverted
        rotate_thigh_marker_sdk(side='R', correction_deg= right_rotation)

    else:

        rotate_shank_marker_sdk(side='L', correction_deg= -left_rotation * .5)  # need to be inverted
        rotate_shank_marker_sdk(side='R', correction_deg= -right_rotation * .5)

        rotate_thigh_marker_sdk(side='L', correction_deg= left_rotation * .5)  # need to be inverted
        rotate_thigh_marker_sdk(side='R', correction_deg= right_rotation * .5)
