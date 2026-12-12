
import numpy as np
from scipy.stats import linregress
from pathlib import Path
from viconnexusapi import ViconNexus


def read_enf(file_path):

    data = {}
    current_section = None

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            # Skip empty lines
            if not line:
                continue

            # Identify section headers like [Node Information]
            if line.startswith('[') and line.endswith(']'):
                current_section = line.strip('[]')
                data[current_section] = {}

            # Extract key-value pairs under the current section
            elif '=' in line and current_section is not None:
                # Split only on the first '=' in case the value contains one
                key, value = line.split('=', 1)

                # Try to convert numeric strings to actual integers (optional but helpful)
                value = value.strip()
                if value.isdigit():
                    value = int(value)

                data[current_section][key.strip()] = value

    return data

def write_enf(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as f:
        for section, params in data.items():
            # Write the section header
            f.write(f"[{section}]\n")

            # Write each key-value pair under the section
            for key, value in params.items():
                # str(value) ensures integers are safely converted back to text
                f.write(f"{key}={str(value)}\n")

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
    file_path, file_name = vicon.GetTrialName()
    if 'walk' not in file_name.lower():
        return
    subjects = vicon.GetSubjectNames()
    if not subjects:
        print("Error: No active subject found in Nexus.")
        return
    subject = subjects[0]

    # Initialize lists to hold frame data (Flexion, Abduction/Valgus, Rotation)
    (l_flex, l_abd, _), l_e = vicon.GetModelOutput(subject, 'LKneeAngles_CGM')
    (r_flex, r_abd, _), r_e = vicon.GetModelOutput(subject, 'RKneeAngles_CGM')

    # get events
    ff1 = vicon.GetEvents(subject, 'General', 'Start')[0][0]
    lf1 = vicon.GetEvents(subject, 'General', 'end_part1')[0][0]
    ff2 = vicon.GetEvents(subject, 'General', 'start_part2')[0][0]
    lf2 = vicon.GetEvents(subject, 'General', 'End')[0][0]

    # cut signals
    l_axis_error = determine_crosstalk(flexion=l_flex[ff1:lf1] + l_flex[ff2:lf2],
                                       varus=l_abd[ff1:lf1] + l_abd[ff2:lf2])
    r_axis_error = determine_crosstalk(flexion=r_flex[ff1:lf1] + r_flex[ff2:lf2],
                                       varus=r_abd[ff1:lf1] + r_abd[ff2:lf2])

    # update enf
    file_path = Path(file_path, file_name)
    enf_file = sorted(list(file_path.parent.glob(f"{file_path.name}*.enf")))[-1]
    enf_data = read_enf(enf_file.as_posix())
    enf_data['TRIAL_INFO']['DESCRIPTION'] = f'L={l_axis_error:.3};R={r_axis_error:.3f}'
    write_enf(enf_data, enf_file.as_posix())
    print(f'knee axis error: L={l_axis_error:.3};R={r_axis_error:.3f}')


if __name__ == "__main__":

    get_error()
