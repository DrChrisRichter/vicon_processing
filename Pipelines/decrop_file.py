
import numpy as np
from viconnexusapi import ViconNexus

# ---------------------------------------------------------
# Refactored Cropping Function
# ---------------------------------------------------------
def decrop_trial():
    """
    Crops the active trial based on marker set presence rather than a raw numeric count.

    :param required_markers: List of marker names that must be present. Defaults to CROPPING_MARKERS.
    :param completion_ratio: Float (0.0 to 1.0). 1.0 requires 100% of required_markers to be present.
    :param frame_buffer: Safety margin (in frames) to pad/trim at start and end boundaries.
    """
    vicon = ViconNexus.ViconNexus()
    total_frames = vicon.GetFrameCount()
    # Apply Region of Interest to Nexus
    vicon.SetTrialRegionOfInterest(1, total_frames-1)
    print(f"Trial successfully cropped in Nexus to 1 and {total_frames-1}.")

# ---------------------------------------------------------
# Execution Entry Point
# ---------------------------------------------------------
if __name__ == "__main__":
    # Option 1: Require 100% of defined markers to be present simultaneously
    decrop_trial()
