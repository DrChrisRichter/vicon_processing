import numpy as np
from scipy.stats import linregress

import numpy as np
from viconnexusapi import ViconNexus


def determine_crosstalk(flexion: list, varus: list):

    # Filter out invalid frames
    flexion, varus = np.array(flexion), np.array(varus)
    valid_frames = ~np.isnan(flexion) & (flexion != 0.0)
    flex_clean = flexion[valid_frames]
    abd_clean = varus[valid_frames]

    if len(flex_clean) < 100:
        print(f"Warning: Not enough valid data frames for examination.")
        return dict()

    # Calculate the error angle using linear regression
    slope, _, _, _, _ = linregress(flex_clean, abd_clean)
    error_angle_deg = np.degrees(np.arctan(slope))

    return error_angle_deg

def get_error():

    vicon = ViconNexus.ViconNexus()
    subjects = vicon.GetSubjectNames()
    if not subjects:
        print("Error: No active subject found in Nexus.")
        return
    subject = subjects[0]

    prefix = side.upper()
    thi_name = f"{prefix}THI"
    backup_name = f"{thi_name}_orig"

    # check enf if force plate are activated
    enf_file = sorted(list(file_path.parent.glob(f"{file_path.with_suffix('').name}*.enf")))[-1]
    enf_data = enf_reader.read_enf(enf_file.as_posix())

    # Open the trial (Path, Timeout in milliseconds)
    vicon.OpenTrial(str(file_path.with_suffix('')), TIMEOUT)

    # check if rotated marker already exists
    org_thi = vicon.GetModelOutput(subject, 'LTHI_org')
    if org_thi != ([], []):
        desc = enf_data['TRIAL_INFO']['DESCRIPTION']
        assert 'L=' in desc and 'R=' in desc, f'No axis error stored (DESCRIPTION:{desc})'
        l_axis_error, r_axis_error = desc.split(';')
        return {'left': float(l_axis_error[2:]), 'right': float(r_axis_error[2:])}

    # Initialize lists to hold frame data (Flexion, Abduction/Valgus, Rotation)
    (l_flex, l_abd, _), l_e = vicon.GetModelOutput(subject, 'LKneeAngles')
    (r_flex, r_abd, _), r_e = vicon.GetModelOutput(subject, 'RKneeAngles')

    # get events
    ff1 = vicon.GetEvents(subject, 'General', 'Start')[0][0]
    lf1 = vicon.GetEvents(subject, 'General', 'toe_off')[0][0]
    ff2 = vicon.GetEvents(subject, 'General', 'impact')[0][0]
    lf2 = vicon.GetEvents(subject, 'General', 'End')[0][0]

    # cut signals
    l_axis_error = determine_crosstalk(flexion=l_flex[ff1:lf1] + l_flex[ff2:lf2],
                                       varus=l_abd[ff1:lf1] + l_abd[ff2:lf2])
    r_axis_error = determine_crosstalk(flexion=r_flex[ff1:lf1] + r_flex[ff2:lf2],
                                       varus=r_abd[ff1:lf1] + r_abd[ff2:lf2])

    # update enf
    enf_data['TRIAL_INFO']['DESCRIPTION'] = f'L={l_axis_error:.3};R={r_axis_error:.3f}'
    enf_reader.write_enf(enf_data, enf_file.as_posix())
    # Pauses the script for 2 seconds
    time.sleep(2)
    # close file
    vicon.CloseTrial(TIMEOUT)
    # Pauses the script for 2 seconds
    time.sleep(2)
