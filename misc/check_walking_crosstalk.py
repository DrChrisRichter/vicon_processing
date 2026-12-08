from datetime import date

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, linregress
import c3d
import sys
from pathlib import Path
import datetime

def get_capture_date(fp):

    import xml.etree.ElementTree as ET
    from datetime import datetime

    tree = ET.parse(fp)  # or your .xml filename
    root = tree.getroot()

    # Extract all <Param> elements into a dictionary
    params = {p.attrib["name"]: p.attrib["value"] for p in root.findall("./Parameters/Param")}

    raw_date = params.get("Capture Date")
    # Output: "2026-Dec-03 12:01:08"
    date_str = datetime.strptime(raw_date, "%Y-%b-%d %H:%M:%S")
    # Or formatted as a 2-digit string (e.g., "49" or "05")
    calendar_week_str = date_str.strftime("%V")

    # Optional: convert to a Python datetime object
    return raw_date, calendar_week_str

def check_and_simulate_crosstalk(c3d_file_path, plotting=False, suffix: str = ''):
    # Initialize lists to hold frame data (Flexion, Abduction/Valgus, Rotation)
    left_flex, left_abd, left_rot = [], [], []
    right_flex, right_abd, right_rot = [], [], []

    try:

        with open(c3d_file_path, 'rb') as handle:
            reader = c3d.Reader(handle)

            # The c3d module pads labels with spaces. Strip them for exact matching.
            labels = [label.strip() for label in reader.point_labels]

            # Locate the Plug-in Gait / CGM2 Euler angle outputs
            add = f'KneeAngles_{suffix}' if suffix != '' else 'KneeAngles'
            left_idx = next((i for i, lbl in enumerate(labels) if lbl.endswith('L' + add)), None)
            right_idx = next((i for i, lbl in enumerate(labels) if lbl.endswith('R' + add)), None)

            if left_idx is None or right_idx is None:
                print(f"Error: Could not find {add} in the C3D file.")
                return dict()

            # Parse the kinematics frame-by-frame
            for frame_no, points, analog in reader.read_frames():
                left_flex.append(points[left_idx, 0])
                left_abd.append(points[left_idx, 1])
                left_rot.append(points[left_idx, 2])

                right_flex.append(points[right_idx, 0])
                right_abd.append(points[right_idx, 1])
                right_rot.append(points[right_idx, 2])

    except Exception as e:
        print(f"Error loading C3D: {e}")
        sys.exit(1)

    try:
        date_of_cap, kw = get_capture_date(c3d_file_path.as_posix().replace('.c3d', '.history'))
    except TypeError:
        date_of_cap, kw = get_capture_date(c3d_file_path.as_posix().replace('.c3d', '.history.xml'))

    sides_data = {
        'Left':  (np.array(left_flex),  np.array(left_abd),  np.array(left_rot)),
        'Right': (np.array(right_flex), np.array(right_abd), np.array(right_rot))
    }

    if plotting:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle("Knee Cross-Talk Diagnostic & Correction Simulator", fontsize=14, fontweight='bold')

    findings_list = dict()
    lab_rot_peaks = {}  # Stores rotation at max flex/ext for bilateral asymmetry check

    for i, (side, (flexion, abduction, rotation)) in enumerate(sides_data.items()):
        # Filter out invalid frames
        valid_frames = ~np.isnan(flexion) & (flexion != 0.0)
        flex_clean = flexion[valid_frames]
        abd_clean = abduction[valid_frames]
        rot_clean = rotation[valid_frames]

        if len(flex_clean) < 100:
            print(f"Warning: Not enough valid data frames for {side} knee.")
            return dict()

        # --- 1. RAW DATA METRICS (CROSS-TALK) ---
        rom_abd = np.max(abd_clean) - np.min(abd_clean)
        corr, _ = pearsonr(flex_clean, abd_clean)

        # Calculate the error angle using linear regression
        slope, intercept, r_value, p_value, std_err = linregress(flex_clean, abd_clean)
        error_angle_deg = np.degrees(np.arctan(slope))
        correction_deg = -error_angle_deg

        # --- 2. SIMULATE THE FIX ---
        theta = np.radians(correction_deg)
        flex_sim = flex_clean * np.cos(theta) - abd_clean * np.sin(theta)
        abd_sim = flex_clean * np.sin(theta) + abd_clean * np.cos(theta)

        rom_sim = np.max(abd_sim) - np.min(abd_sim)
        corr_sim, _ = pearsonr(flex_sim, abd_sim)

        passed_test = abs(corr) <= 0.5

        # --- 3. LAB TEST (TRANSVERSE ROTATION AT MAX FLEX / EXT) ---
        idx_max_flex = np.argmax(flex_clean)
        idx_max_ext = np.argmin(flex_clean)

        rot_at_max_flex = float(rot_clean[idx_max_flex])
        rot_at_max_ext = float(rot_clean[idx_max_ext])
        rot_range_flex_ext = abs(rot_at_max_flex - rot_at_max_ext)
        lab_rot_range_passed = rot_range_flex_ext < 20.0

        lab_rot_peaks[side] = {
            'rot_max_flex': rot_at_max_flex,
            'rot_max_ext': rot_at_max_ext
        }

        findings_list[side] = {
            'date': date_of_cap,
            'calendar_week': kw,
            'corr': corr,
            'error_angle_deg': error_angle_deg,
            'passed_test': passed_test,
            'lab_rot_range_deg': rot_range_flex_ext,
            'lab_rot_range_passed': lab_rot_range_passed
        }

        if plotting:
            # --- 4. PLOTTING ---
            ax = axes[i]
            raw_color = 'blue' if side == 'Left' else 'red'

            ax.scatter(flex_clean, abd_clean, alpha=0.3, s=5, c=raw_color, label='Raw Data')
            ax.scatter(flex_sim, abd_sim, alpha=0.6, s=5, c='green', label=f'Simulated Fix ({correction_deg:+.1f}°)')

            ax.set_title(f"{side} Knee", fontweight='bold')
            ax.set_xlabel("Flexion / Extension (deg)")
            ax.set_ylabel("Abduction / Adduction (deg)")
            ax.grid(True, linestyle='--', alpha=0.7)
            ax.legend(loc='upper right', fontsize=9)

            textstr = (f"RAW\n"
                       f"ROM: {rom_abd:.1f}°\n"
                       f"Corr: {corr:.2f}\n"
                       f"Rot Range: {rot_range_flex_ext:.1f}°\n"
                       f"----------\n"
                       f"SIMULATED\n"
                       f"ROM: {rom_sim:.1f}°\n"
                       f"Corr: {corr_sim:.2f}")
            props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray')
            ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
                    verticalalignment='top', bbox=props, family='monospace')

    # --- 5. BILATERAL LAB TEST (ASYMMETRY CHECK) ---
    # Positive value means Left is more internally rotated than Right
    asym_max_flex = lab_rot_peaks['Left']['rot_max_flex'] - lab_rot_peaks['Right']['rot_max_flex']
    asym_max_ext = lab_rot_peaks['Left']['rot_max_ext'] - lab_rot_peaks['Right']['rot_max_ext']

    asym_flex_passed = -10.0 <= asym_max_flex <= 10.0
    asym_ext_passed = -10.0 <= asym_max_ext <= 10.0

    lab_all_passed = (
        asym_flex_passed and
        asym_ext_passed and
        findings_list['Left']['lab_rot_range_passed'] and
        findings_list['Right']['lab_rot_range_passed']
    )

    findings_list['LabTest'] = {
        'asym_max_flex_deg': asym_max_flex,
        'asym_max_ext_deg': asym_max_ext,
        'asym_flex_passed': asym_flex_passed,
        'asym_ext_passed': asym_ext_passed,
        'passed_test': lab_all_passed
    }

    if plotting:
        plt.tight_layout()
        plt.show()

    return findings_list

def generate_crosstalk_summary(df):

    if df.empty:
        print("No valid data found to summarize.")
        return

    # Count all 'no walk' rows and isolate valid walking trials
    map_no_walk = df['last_walk_file'] != 'no walk'
    count_no_walk = int((df['last_walk_file'] == 'no walk').sum())
    with_walk = df[map_no_walk]

    total_files = len(df)
    valid_walks = len(with_walk)

    if valid_walks == 0:
        print(f"Total Trials Analyzed : {total_files} (All {count_no_walk} had no walking trial).")
        return

    # --- 1. CORRELATION CROSS-TALK METRICS ---
    ct_both_passed = int((with_walk['Left_passed_test'].to_numpy() + with_walk['Right_passed_test'].to_numpy() == 2).sum())
    ct_both_fail_rate = ((valid_walks - ct_both_passed) / valid_walks) * 100

    l_passed = int(with_walk['Left_passed_test'].sum())
    l_fail_rate = ((valid_walks - l_passed) / valid_walks) * 100
    l_avg_err = with_walk['Left_error_angle_deg'].abs().mean()
    l_max_err = with_walk['Left_error_angle_deg'].abs().max()

    r_passed = int(with_walk['Right_passed_test'].sum())
    r_fail_rate = ((valid_walks - r_passed) / valid_walks) * 100
    r_avg_err = with_walk['Right_error_angle_deg'].abs().mean()
    r_max_err = with_walk['Right_error_angle_deg'].abs().max()

    # --- 2. LAB TEST (TRANSVERSE ROTATION) METRICS ---
    lab_all_passed = int(with_walk['LabTest_passed_test'].sum())
    lab_fail_rate = ((valid_walks - lab_all_passed) / valid_walks) * 100

    lab_asym_flex_pass = int(with_walk['LabTest_asym_flex_passed'].sum())
    lab_asym_ext_pass = int(with_walk['LabTest_asym_ext_passed'].sum())
    lab_l_rot_pass = int(with_walk['Left_lab_rot_range_passed'].sum())
    lab_r_rot_pass = int(with_walk['Right_lab_rot_range_passed'].sum())

    # --- 3. METHOD AGREEMENT (BOTH SCRIPTS PASS) ---
    both_methods_passed = int((
        with_walk['Left_passed_test'] &
        with_walk['Right_passed_test'] &
        with_walk['LabTest_passed_test']
    ).sum())
    both_methods_fail_rate = ((valid_walks - both_methods_passed) / valid_walks) * 100

    # --- PRINT DASHBOARD ---
    print("==================================================")
    print("      BATCH CROSS-TALK & LAB QA SUMMARY           ")
    print("==================================================")
    print(f"Total Trials in Dataset       : {total_files}")
    print(f"Trials with No Walking File   : {count_no_walk}")
    print(f"Valid Walking Trials Analyzed : {valid_walks}")
    print("--------------------------------------------------")
    print("OVERALL PASS RATES (Out of Valid Walks):")
    print(f"  Correlation Test (Both Legs): {ct_both_passed} / {valid_walks} (Failed: {ct_both_fail_rate:.1f}%)")
    print(f"  Lab Rotation Test (All 4)   : {lab_all_passed} / {valid_walks} (Failed: {lab_fail_rate:.1f}%)")
    print(f"  Passed BOTH Methods         : {both_methods_passed} / {valid_walks} (Failed: {both_methods_fail_rate:.1f}%)")
    print("--------------------------------------------------")

    print("LEFT KNEE STATS:")
    print(f"  Cross-Talk Pass : {l_passed} / {valid_walks} (Failed: {l_fail_rate:.1f}%)")
    print(f"  Avg Error Angle : {l_avg_err:.2f}° (Max: {l_max_err:.2f}°)")
    print(f"  Avg Correlation : {with_walk['Left_corr'].abs().mean():.3f}")
    print(f"  Lab Rot Range   : {with_walk['Left_lab_rot_range_deg'].mean():.2f}° avg (Pass <20°: {lab_l_rot_pass}/{valid_walks})")
    print("--------------------------------------------------")

    print("RIGHT KNEE STATS:")
    print(f"  Cross-Talk Pass : {r_passed} / {valid_walks} (Failed: {r_fail_rate:.1f}%)")
    print(f"  Avg Error Angle : {r_avg_err:.2f}° (Max: {r_max_err:.2f}°)")
    print(f"  Avg Correlation : {with_walk['Right_corr'].abs().mean():.3f}")
    print(f"  Lab Rot Range   : {with_walk['Right_lab_rot_range_deg'].mean():.2f}° avg (Pass <20°: {lab_r_rot_pass}/{valid_walks})")
    print("--------------------------------------------------")

    print("BILATERAL LAB ASYMMETRY STATS (±10° Limit):")
    print(f"  Max Flexion Asym: {with_walk['LabTest_asym_max_flex_deg'].abs().mean():.2f}° avg abs (Pass: {lab_asym_flex_pass}/{valid_walks})")
    print(f"  Max Ext Asym    : {with_walk['LabTest_asym_max_ext_deg'].abs().mean():.2f}° avg abs (Pass: {lab_asym_ext_pass}/{valid_walks})")
    print("==================================================")


if __name__ == "__main__":

    base_path = Path(r'C:\vicontest\SSCData')
    # The '**/Walk*.c3d' tells it to look through all intermediate folders
    df = pd.DataFrame()
    for subject_path in base_path.iterdir():
        if not subject_path.is_dir():
            continue
        print(subject_path)
        subject_name = subject_path.name
        files = sorted(list(subject_path.glob('*/Walk*.c3d')))
        try:
            use_file = files[-1]
            # Replace with your specific file path
            out = check_and_simulate_crosstalk(use_file)
            file_name = use_file.name
        except IndexError:
            proxy_file = sorted(list(subject_path.glob('*/CMJ*.c3d')))[0]
            try:
                date_of_cap, kw = get_capture_date(proxy_file.as_posix().replace('.c3d', '.history'))
            except:
                date_of_cap, kw = get_capture_date(proxy_file.as_posix().replace('.c3d', '.history.xml'))
            print(subject_name + ' no walk')
            file_name = 'no walk'
            out = {
                'Left': {
                    'corr': np.nan, 'error_angle_deg': np.nan, 'passed_test': np.nan,'date': date_of_cap,
                    'calendar_week': kw
                },
                'Right': {
                    'corr': np.nan, 'error_angle_deg': np.nan, 'passed_test': np.nan,'date': date_of_cap,
                    'calendar_week': kw
                }
            }

        # Flatten and load into a single-row DataFrame
        new = pd.json_normalize([out], sep='_')
        new.index = [subject_name]
        new['last_walk_file'] = file_name
        df = pd.concat([df, new], ignore_index=False)

    # Run the function
    df['Left_passed_test'] = df['Left_passed_test'] == 1
    df['Right_passed_test'] = df['Right_passed_test'] == 1
    generate_crosstalk_summary(df=df)
    date_today = datetime.datetime.now().strftime('%Y%m%d')
    df.to_excel(base_path.joinpath(fr'{date_today}_summary_knee_axis.xlsx'))

    #out = check_and_simulate_crosstalk(r'C:\vicontest\SSCData\SD 392637 T2\New Session\Walk2.c3d')
    #print(out)
    #out = check_and_simulate_crosstalk(r'C:\vicontest\SSCData\SD 392637 T2\New Session\Walk2.c3d', suffix='CGM')
    #print(out)
    #out = check_and_simulate_crosstalk(r'C:\vicontest\VIP\HOF 391843 T2\New Session\Walk2.c3d', suffix='CGM_ROT')
    #print(out)
