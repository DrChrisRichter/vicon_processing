import numpy as np

import numpy as np
import c3d
import matplotlib.pyplot as plt


def compute_dempster_com(c3d_file_path):

    print(f"Loading C3D for Dempster CoM Calculation: {c3d_file_path}")

    # 1. DEMPSTER'S ANTHROPOMETRIC CONSTANTS
    # Mass fractions (must sum to 1.0)
    MASS_FRAC = {
        'HAT': 0.678,  # Head, Arms, Trunk combined
        'Thigh': 0.100,  # Each thigh
        'Shank': 0.0465,  # Each shank
        'Foot': 0.0145  # Each foot
    }

    # CoM location as a percentage from the Proximal joint to the Distal joint
    COM_PROX = {
        'Thigh': 0.433,  # 43.3% from Hip to Knee
        'Shank': 0.433,  # 43.3% from Knee to Ankle
        'Foot': 0.500  # ~50% from Ankle to Toe (proxy for Heel-Toe)
    }

    # Markers needed for the segment endpoints
    targets = ['LASI', 'RASI', 'LPSI', 'RPSI', 'LKNE', 'RKNE', 'LANK', 'RANK', 'LTOE', 'RTOE']
    trajectories = {target: [] for target in targets}

    try:
        with open(c3d_file_path, 'rb') as handle:
            reader = c3d.Reader(handle)
            labels = [label.strip() for label in reader.point_labels]

            # Map labels to indices
            indices = {}
            for target in targets:
                idx = next((i for i, lbl in enumerate(labels) if lbl.endswith(target)), None)
                if idx is None and target in ['LPSI', 'RPSI']:
                    idx = next((i for i, lbl in enumerate(labels) if lbl.endswith('SACR')), None)  # Fallback
                indices[target] = idx

            if None in indices.values():
                print(f"Error: Missing essential markers for Dempster model: {indices}")
                return None

            # Extract frames
            for frame_no, points, analog in reader.read_frames():
                for target, idx in indices.items():
                    trajectories[target].append(points[idx, :3])

    except Exception as e:
        print(f"Error reading C3D: {e}")
        return None

    # Convert all to numpy arrays (Frames x 3 coordinates)
    m = {k: np.array(v) for k, v in trajectories.items()}

    # 2. DEFINE JOINT CENTERS (Proxies using markers)
    # If your C3D has modeled joint centers (e.g., 'LHJC'), use those instead of these approximations.
    mid_pelvis = (m['LASI'] + m['RASI'] + m['LPSI'] + m['RPSI']) / 4.0
    l_hip = mid_pelvis  # Simplified proxy; true HJC is internal
    r_hip = mid_pelvis

    # 3. CALCULATE SEGMENT CENTERS OF MASS (3D Vectors)
    # Equation: Proximal + (Distal - Proximal) * Dempster_Percentage
    com_l_thigh = l_hip + (m['LKNE'] - l_hip) * COM_PROX['Thigh']
    com_r_thigh = r_hip + (m['RKNE'] - r_hip) * COM_PROX['Thigh']

    com_l_shank = m['LKNE'] + (m['LANK'] - m['LKNE']) * COM_PROX['Shank']
    com_r_shank = m['RKNE'] + (m['RANK'] - m['RKNE']) * COM_PROX['Shank']

    com_l_foot = m['LANK'] + (m['LTOE'] - m['LANK']) * COM_PROX['Foot']
    com_r_foot = m['RANK'] + (m['RTOE'] - m['RANK']) * COM_PROX['Foot']

    # HAT (Head, Arms, Trunk) CoM
    # Without upper body markers, we anchor HAT to the pelvis.
    # True HAT CoM is ~T9 vertebra, but dynamically it translates with the pelvis.
    com_hat = mid_pelvis

    # 4. COMPUTE WHOLE-BODY COM (Weighted Sum)
    whole_body_com = (
            (com_hat * MASS_FRAC['HAT']) +
            (com_l_thigh * MASS_FRAC['Thigh']) + (com_r_thigh * MASS_FRAC['Thigh']) +
            (com_l_shank * MASS_FRAC['Shank']) + (com_r_shank * MASS_FRAC['Shank']) +
            (com_l_foot * MASS_FRAC['Foot']) + (com_r_foot * MASS_FRAC['Foot'])
    )

    # Plot the result
    plt.figure(figsize=(10, 4))
    plt.plot(whole_body_com[:, 2], color='purple', label='Vertical (Z) CoM')
    plt.title("Dempster Whole-Body CoM (Vertical)")
    plt.ylabel("Millimeters")
    plt.grid(True, alpha=0.5)
    plt.legend()
    plt.show()

    return whole_body_com


# Example usage:
# dempster_com = compute_dempster_com("your_walking_trial.c3d")


def push_com_to_vicon(vicon, subject, com_trajectory, marker_name='Dempster_CoM'):
    print(f"--- Pushing {marker_name} to Vicon Nexus for subject: {subject} ---")

    # 1. Create the Modeled Marker in the Nexus subject tree
    try:
        # If it doesn't exist, Nexus creates it. If it does, it usually throws a minor exception we can ignore.
        vicon.CreateModeledMarker(subject, marker_name)
        print(f"  > Created new Modeled Marker: {marker_name}")
    except Exception as e:
        print(f"  > Marker {marker_name} likely already exists. Overwriting data...")

    # 2. Extract X, Y, Z from the numpy array
    x_coords = com_trajectory[:, 0]
    y_coords = com_trajectory[:, 1]
    z_coords = com_trajectory[:, 2]

    # 3. Create the 'exists' mask (Vicon needs a boolean list)
    # If the math resulted in NaNs (e.g., due to missing markers), mark as False
    exists_mask = ~np.isnan(x_coords)

    # 4. Clean NaNs to 0.0 (Vicon API crashes if you send it literal 'NaN' floats)
    x_clean = np.where(exists_mask, x_coords, 0.0)
    y_clean = np.where(exists_mask, y_coords, 0.0)
    z_clean = np.where(exists_mask, z_coords, 0.0)

    # 5. Push to Vicon
    try:
        vicon.SetTrajectory(subject,
                            marker_name,
                            [float(v) for v in x_clean],
                            [float(v) for v in y_clean],
                            [float(v) for v in z_clean],
                            [bool(v) for v in exists_mask])
        print(f"  > Successfully wrote {len(x_clean)} frames to Vicon.")
    except Exception as e:
        print(f"  > Failed to push trajectory: {e}")

# ==========================================
# HOW TO USE IT IN YOUR WORKFLOW:
# ==========================================
# 1. Compute the array using the function from earlier
# whole_body_com = compute_dempster_com("your_trial.c3d")
#
# 2. Push it to your active Nexus session
# push_com_to_vicon(vicon, "VH_361904_T2", whole_body_com)