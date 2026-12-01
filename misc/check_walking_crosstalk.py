import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, linregress
import c3d
import sys
from pathlib import Path


def check_and_simulate_crosstalk(c3d_file_path, plotting=False):

    #print(f"Loading C3D file: {c3d_file_path}\n")

    # Initialize lists to hold frame data
    left_flex, left_abd = [], []
    right_flex, right_abd = [], []

    try:
        with open(c3d_file_path, 'rb') as handle:
            reader = c3d.Reader(handle)

            # The c3d module pads labels with spaces. Strip them for exact matching.
            labels = [label.strip() for label in reader.point_labels]

            # Locate the Plug-in Gait Euler angle outputs
            left_idx = next((i for i, lbl in enumerate(labels) if lbl.endswith('LKneeAngles')), None)
            right_idx = next((i for i, lbl in enumerate(labels) if lbl.endswith('RKneeAngles')), None)

            if left_idx is None or right_idx is None:
                print("Error: Could not find 'LKneeAngles' or 'RKneeAngles' in the C3D file.")
                return dict()

            # Parse the kinematics frame-by-frame
            for frame_no, points, analog in reader.read_frames():
                left_flex.append(points[left_idx, 0])
                right_flex.append(points[right_idx, 0])

                left_abd.append(points[left_idx, 1])
                right_abd.append(points[right_idx, 1])

    except Exception as e:
        print(f"Error loading C3D: {e}")
        sys.exit(1)

    sides_data = {
        'Left': (np.array(left_flex), np.array(left_abd)),
        'Right': (np.array(right_flex), np.array(right_abd))
    }

    if plotting:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle("Knee Cross-Talk Diagnostic & Correction Simulator", fontsize=14, fontweight='bold')

    findings_list = dict()

    for i, (side, (flexion, abduction)) in enumerate(sides_data.items()):
        # Filter out invalid frames
        valid_frames = ~np.isnan(flexion) & (flexion != 0.0)
        flex_clean = flexion[valid_frames]
        abd_clean = abduction[valid_frames]

        if len(flex_clean) < 100:
            print(f"Warning: Not enough valid data frames for {side} knee.")
            return dict()

        # --- 1. RAW DATA METRICS ---
        rom_abd = np.max(abd_clean) - np.min(abd_clean)
        corr, _ = pearsonr(flex_clean, abd_clean)

        # Calculate the error angle using linear regression
        slope, intercept, r_value, p_value, std_err = linregress(flex_clean, abd_clean)
        error_angle_deg = np.degrees(np.arctan(slope))
        correction_deg = -error_angle_deg

        # --- 2. SIMULATE THE FIX ---
        theta = np.radians(correction_deg)

        # Apply 2D Rotation Matrix
        flex_sim = flex_clean * np.cos(theta) - abd_clean * np.sin(theta)
        abd_sim = flex_clean * np.sin(theta) + abd_clean * np.cos(theta)

        # Calculate theoretical post-fix metrics
        rom_sim = np.max(abd_sim) - np.min(abd_sim)
        corr_sim, _ = pearsonr(flex_sim, abd_sim)

        # --- 3. CONSOLE REPORT ---
        #print(f"=== {side} Knee ===")
        #print(f"Raw ROM: {rom_abd:.2f}° | Raw Correlation: {corr:.3f}")
        if abs(corr) > 0.5:
            #print(f"⚠️ FLAG: Severe cross-talk detected.")
            #print(f"-> Calculated Axis Error: {error_angle_deg:.2f}°")
            #print(f"-> Recommended Software Adjustment: {correction_deg:+.2f}° to Knee Offset")
            #print(f"-> Simulated New ROM: {rom_sim:.2f}° | Simulated New Correlation: {corr_sim:.3f}\n")
            passed_test = 0
        else:
            #print("✅ PASS: Kinematics look anatomically sound. No adjustment needed.\n")
            passed_test = 1
        findings_list[side] = {
            'corr': corr, 'error_angle_deg': error_angle_deg, 'passed_test': passed_test
        }

        if plotting:
            # --- 4. PLOTTING ---
            ax = axes[i]
            raw_color = 'blue' if side == 'Left' else 'red'

            # Plot Raw Data
            ax.scatter(flex_clean, abd_clean, alpha=0.3, s=5, c=raw_color, label='Raw Data')
            # Plot Simulated Fixed Data
            ax.scatter(flex_sim, abd_sim, alpha=0.6, s=5, c='green', label=f'Simulated Fix ({correction_deg:+.1f}°)')

            ax.set_title(f"{side} Knee", fontweight='bold')
            ax.set_xlabel("Flexion / Extension (deg)")
            ax.set_ylabel("Abduction / Adduction (deg)")
            ax.grid(True, linestyle='--', alpha=0.7)
            ax.legend(loc='upper right', fontsize=9)

            # Text box with before/after stats
            textstr = (f"RAW\n"
                       f"ROM: {rom_abd:.1f}°\n"
                       f"Corr: {corr:.2f}\n"
                       f"----------\n"
                       f"SIMULATED\n"
                       f"ROM: {rom_sim:.1f}°\n"
                       f"Corr: {corr_sim:.2f}")
            props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray')
            ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                    verticalalignment='top', bbox=props, family='monospace')

    if plotting:
        plt.tight_layout()
        plt.show()

    return findings_list


def generate_crosstalk_summary(df):

    total_files = len(df)

    # Calculate Both Limbs Metrics
    both_passed = (df['Left_passed_test'] & df['Right_passed_test']).sum()
    both_fail_rate = ((total_files - both_passed) / total_files) * 100

    # Calculate Left Knee Metrics
    l_passed = df['Left_passed_test'].sum()
    l_fail_rate = ((total_files - l_passed) / total_files) * 100
    l_avg_err = df['Left_error_angle_deg'].abs().mean()
    l_max_err = df['Left_error_angle_deg'].abs().max()

    # Calculate Right Knee Metrics
    r_passed = df['Right_passed_test'].sum()
    r_fail_rate = ((total_files - r_passed) / total_files) * 100
    r_avg_err = df['Right_error_angle_deg'].abs().mean()
    r_max_err = df['Right_error_angle_deg'].abs().max()

    # Print the Dashboard
    print("==================================================")
    print("      BATCH CROSS-TALK ANALYSIS SUMMARY           ")
    print("==================================================")
    print(f"Total Walking Trials Analyzed : {total_files}")
    print(f"Fully Clean Trials (Both Pass): {both_passed} / {total_files} (Failed: {both_fail_rate:.1f}%)")
    print("--------------------------------------------------")

    print("LEFT KNEE STATS:")
    print(f"  Passed Test     : {l_passed} / {total_files} (Failed: {l_fail_rate:.1f}%)")
    print(f"  Avg Error Angle : {l_avg_err:.2f}°")
    print(f"  Max Error Angle : {l_max_err:.2f}°")
    print(f"  Avg Correlation : {df['Left_corr'].abs().mean():.3f}")
    print("--------------------------------------------------")

    print("RIGHT KNEE STATS:")
    print(f"  Passed Test     : {r_passed} / {total_files} (Failed: {r_fail_rate:.1f}%)")
    print(f"  Avg Error Angle : {r_avg_err:.2f}°")
    print(f"  Max Error Angle : {r_max_err:.2f}°")
    print(f"  Avg Correlation : {df['Right_corr'].abs().mean():.3f}")
    print("==================================================")



if __name__ == "__main__":

    base_path = Path(r'C:\vicontest\SSCData')
    # The '**/Walk*.c3d' tells it to look through all intermediate folders
    df = pd.DataFrame()
    for subject_path in base_path.iterdir():
        if not subject_path.is_dir():
            continue
        subject_name = subject_path.name
        files = sorted(list(subject_path.glob('*/Walk*.c3d')))
        try:
            use_file = files[-1]
            # Replace with your specific file path
            out = check_and_simulate_crosstalk(use_file)
            file_name = use_file.name
        except IndexError:
            print(subject_name + ' no walk')
            file_name = 'no walk'
            out = {
                'Left': {'corr': np.nan, 'error_angle_deg': np.nan, 'passed_test': np.nan},
                'Right': {'corr': np.nan, 'error_angle_deg': np.nan, 'passed_test': np.nan}
            }

        # Flatten and load into a single-row DataFrame
        new = pd.json_normalize([out], sep='_')
        new.index = [subject_name]
        new['last_walk_file'] = file_name
        df = pd.concat([df, new], ignore_index=False)

    # Run the function
    generate_crosstalk_summary(df=df)
    df.to_excel('summary_knee_axis_v2.xlsx')