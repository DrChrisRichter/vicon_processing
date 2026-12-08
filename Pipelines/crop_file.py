
import numpy as np
from viconnexusapi import ViconNexus

MARKERS = [
    'C7', 'T10', 'CLAV', 'STRN', 'LSHO', 'RSHO',
    'LASI', 'RASI', 'LPSI', 'RPSI', 'LPEL', 'RPEL',
    'LTHIA', 'LTHI', 'LKNE', 'LTIBA', 'LTIB', 'LANK', 'LHEE', 'LTOE',
    'RTHIA', 'RTHI', 'RKNE', 'RTIBA', 'RTIB', 'RANK', 'RHEE', 'RTOE',
]

# ---------------------------------------------------------
# Refactored Cropping Function
# ---------------------------------------------------------
def crop_trial_by_marker_completeness(frame_buffer=3):
    """
    Crops the active trial based on marker set presence rather than a raw numeric count.

    :param required_markers: List of marker names that must be present. Defaults to CROPPING_MARKERS.
    :param completion_ratio: Float (0.0 to 1.0). 1.0 requires 100% of required_markers to be present.
    :param frame_buffer: Safety margin (in frames) to pad/trim at start and end boundaries.
    """
    vicon = ViconNexus.ViconNexus()
    subjects = vicon.GetSubjectNames()
    if not subjects:
        print("Error: No subject found in the active trial.")
        return

    subject = subjects[0]

    start_frame, end_frame = 0, np.inf
    _, file_name = vicon.GetTrialName()
    if 'walk' in file_name.lower():
        for marker in MARKERS:
            _, _, _, e = vicon.GetTrajectory(subject, marker)
            e = np.array(e)
            # Determine start and end boundaries with safety buffer
            raw_start = int(np.where(e)[0][0] + 1)
            raw_end = int(np.where(~e[raw_start:])[0][0] - 1)
            if raw_start > start_frame:
                start_frame = raw_start
            if raw_end < end_frame:
                end_frame = raw_end
    else:
        for marker in MARKERS:
            _, _, _, e = vicon.GetTrajectory(subject, marker)
            # Determine start and end boundaries with safety buffer
            raw_start = int(np.where(e)[0][0] + 1)
            raw_end = int(np.where(e)[0][-1] - 1)
            if raw_start > start_frame:
                start_frame = raw_start
            if raw_end < end_frame:
                end_frame = raw_end

    print(f"Auto-Crop Range Detected:")
    print(f"  > Raw Valid Window: Frame {start_frame} to {end_frame}")

    # Apply Region of Interest to Nexus
    try:
        vicon.SetTrialRegionOfInterest(start_frame, end_frame)
        print("Trial successfully cropped in Nexus.")
    except Exception as e:
        print(f"Error applying trial range in Nexus: {e}")


# ---------------------------------------------------------
# Execution Entry Point
# ---------------------------------------------------------
if __name__ == "__main__":

    # Option 1: Require 100% of defined markers to be present simultaneously
    crop_trial_by_marker_completeness(frame_buffer=3)

    # Option 2: Require 95% of defined markers to be present (allows 1-2 minor dropouts at start/end)
    # crop_trial_by_marker_completeness(completion_ratio=0.95, frame_buffer=3)