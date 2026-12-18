from pathlib import Path
import time
import os

from src import enf_reader
from viconnexusapi import ViconNexus

# 1. Initialize the connection to the running Vicon Nexus application
vicon = ViconNexus.ViconNexus()

# Option 2: Forward slashes everywhere (Windows Python understands this perfectly)
SUCCESS_KEY = 'V2.024'
TIMEOUT = 600000
MACRO_PATH = ""

def static_pig_cgm(static_path):

    # model static file
    print(f"{static_path.with_suffix('')} > Running static PiG, CGM...")
    # check enf if force plate are activated
    enf_file = sorted(list(static_path.parent.glob(f"{static_path.with_suffix('').name}*.enf")))[-1]
    enf_data = enf_reader.read_enf(enf_file.as_posix())
    # check if file should be processed
    if 'NOTES' in enf_data['TRIAL_INFO']:
        if enf_data['TRIAL_INFO']['NOTES'] == SUCCESS_KEY + ';PiG,CGM':
            return True
    vicon.OpenTrial(str(static_path.with_suffix('')), TIMEOUT)
    time.sleep(2)
    vicon.RunPipeline('vicon_Static', MACRO_PATH, TIMEOUT)
    time.sleep(2)
    subject = vicon.GetSubjectNames()[0]
    pig = vicon.GetModelOutput(subject, 'PEL')
    cgm = vicon.GetModelOutput(subject, 'PELVIS_CGM')
    time.sleep(2)
    vicon.CloseTrial(TIMEOUT)
    time.sleep(2)
    if pig == ([], []) or cgm == ([], []):
        enf_data['TRIAL_INFO']['NOTES'] = 'ERROR'
        enf_reader.write_enf(enf_data, enf_file.as_posix())
        return False

    enf_data['TRIAL_INFO']['NOTES'] = SUCCESS_KEY + ';PiG,CGM'
    enf_reader.write_enf(enf_data, enf_file.as_posix())
    return True

def static_cgm_rot(static_path):

    # model static file
    print(f"{static_path.with_suffix('')} > Running static CGM_ROT...")
    # check enf if force plate are activated
    enf_file = sorted(list(static_path.parent.glob(f"{static_path.with_suffix('').name}*.enf")))[-1]
    enf_data = enf_reader.read_enf(enf_file.as_posix())
    if enf_data['TRIAL_INFO']['NOTES'] == SUCCESS_KEY + ';PiG,CGM,CGM_ROT':
        return True

    vicon.OpenTrial(str(static_path.with_suffix('')), TIMEOUT)
    time.sleep(2)
    vicon.RunPipeline('vicon_RotateStatic', MACRO_PATH, TIMEOUT)
    time.sleep(2)
    subject = vicon.GetSubjectNames()[0]
    l_rot_thigh = vicon.GetModelOutput(subject, 'LTHI_orig')
    r_rot_thigh = vicon.GetModelOutput(subject, 'RTHI_orig')
    time.sleep(2)
    vicon.CloseTrial(TIMEOUT)
    time.sleep(2)
    if l_rot_thigh == ([], []) and r_rot_thigh == ([], []):
        enf_data['TRIAL_INFO']['NOTES'] = 'ERROR during CGM_ROT'
        enf_reader.write_enf(enf_data, enf_file.as_posix())
        return False

    enf_data['TRIAL_INFO']['NOTES'] = SUCCESS_KEY + ';PiG,CGM,CGM_ROT'
    enf_reader.write_enf(enf_data, enf_file.as_posix())
    return True

def dynamic_pig_cgm(file_path: Path):

    # check enf if force plate are activated
    enf_file = sorted(list(file_path.parent.glob(f"{file_path.with_suffix('').name}*.enf")))[-1]
    enf_data = enf_reader.read_enf(enf_file.as_posix())
    # check if file should be processed
    if 'NOTES' in enf_data['TRIAL_INFO']:
        if SUCCESS_KEY + ';PiG,CGM' in enf_data['TRIAL_INFO']['NOTES']:
            return True
    # delete c3d to make sure GRF is fully recovered
    try:
        os.remove(file_path.with_suffix('').as_posix() + '.c3d')
    except FileNotFoundError:
        pass
    # check if c3d should be labeled invalid
    if 'DESCRIPTION' in enf_data['TRIAL_INFO']:
        if enf_data['TRIAL_INFO']['DESCRIPTION'] in ['NS', 'DC', 'PC']:
            return True
        elif 'PC' in enf_data['TRIAL_INFO']['DESCRIPTION']:
            return True
        elif 'mm' in enf_data['TRIAL_INFO']['DESCRIPTION'].lower():
            return True
    # set FPs
    if 'FP1' not in enf_data['TRIAL_INFO'] or 'FP2' not in enf_data['TRIAL_INFO']:
        enf_data['TRIAL_INFO']['FP1'] = 'Auto'
        enf_data['TRIAL_INFO']['FP2'] = 'Auto'
        enf_reader.write_enf(enf_data, enf_file.as_posix())
    else:
        if (enf_data['TRIAL_INFO']['FP1'] == 'Invalid' and
                enf_data['TRIAL_INFO']['FP2'] == 'Invalid'):
            enf_data['TRIAL_INFO']['FP1'] = 'Auto'
            enf_data['TRIAL_INFO']['FP2'] = 'Auto'
            enf_reader.write_enf(enf_data, enf_file.as_posix())

    # Open the trial (Path, Timeout in milliseconds)
    vicon.OpenTrial(str(file_path.with_suffix('')), TIMEOUT)
    print(f"{file_path.with_suffix('')} > Running PiG, CGM ...")
    # 4. Call RunPipeline with all three arguments
    time.sleep(2)
    vicon.RunPipeline('baio_ReconstructAndMdl_1', MACRO_PATH, TIMEOUT)
    time.sleep(1)
    # check if CGM is in file
    subject = vicon.GetSubjectNames()[0]
    pig = vicon.GetModelOutput(subject, 'PEL')
    cgm = vicon.GetModelOutput(subject, 'PELVIS_CGM')
    if pig == ([], []) or cgm == ([], []):
        enf_data['TRIAL_INFO']['NOTES'] = 'ERROR'
        enf_reader.write_enf(enf_data, enf_file.as_posix())
        vicon.CloseTrial(TIMEOUT)
        return False
    time.sleep(1)
    vicon.RunPipeline('baio_ReconstructAndMdl_2', MACRO_PATH, TIMEOUT)
    time.sleep(1)
    # update enf
    enf_data = enf_reader.read_enf(enf_file.as_posix())
    enf_data['TRIAL_INFO']['NOTES'] = SUCCESS_KEY + ';PiG,CGM'
    enf_reader.write_enf(enf_data, enf_file.as_posix())
    # Pauses the script for 2 seconds
    time.sleep(1)
    # close file
    vicon.CloseTrial(TIMEOUT)
    # Pauses the script for 2 seconds
    time.sleep(1)
    return True

def dynamic_cgm_rot(file_path: Path):

    # check enf if force plate are activated
    enf_file = sorted(list(file_path.parent.glob(f"{file_path.with_suffix('').name}*.enf")))[-1]
    enf_data = enf_reader.read_enf(enf_file.as_posix())
    # check if file should be processed
    if 'NOTES' in enf_data['TRIAL_INFO']:
        if enf_data['TRIAL_INFO']['NOTES'] == SUCCESS_KEY + ';PiG,CGM,CGM_ROT':
            return True
        if enf_data['TRIAL_INFO']['NOTES'].upper() == 'ERROR':
            return True
    # check if c3d should be labeled invalid
    if 'DESCRIPTION' in enf_data['TRIAL_INFO']:
        if enf_data['TRIAL_INFO']['DESCRIPTION'] in ['NS']:
            return True
        elif 'PC' in enf_data['TRIAL_INFO']['DESCRIPTION']:
            return True
        elif 'mm' in enf_data['TRIAL_INFO']['DESCRIPTION'].lower():
            return True
    # Open the trial (Path, Timeout in milliseconds)
    vicon.OpenTrial(str(file_path.with_suffix('')), TIMEOUT)
    print(f"{file_path.with_suffix('')} > Running: CGM_ROT ...")
    # 4. Call RunPipeline with all three arguments
    time.sleep(2)
    vicon.RunPipeline('vicon_RotatedMdl', MACRO_PATH, TIMEOUT)
    time.sleep(1)
    # check if CGM is in file
    subject = vicon.GetSubjectNames()[0]
    l_thi = vicon.GetModelOutput(subject, 'LTHI_orig')
    r_thi = vicon.GetModelOutput(subject, 'RTHI_orig')
    cgm = vicon.GetModelOutput(subject, 'PELVIS_CGM_ROT')
    if l_thi == ([], []) or r_thi == ([], []) or cgm == ([], []):
        enf_data['TRIAL_INFO']['NOTES'] = 'ERROR'
        enf_reader.write_enf(enf_data, enf_file.as_posix())
        return False
    time.sleep(1)
    # update enf
    enf_data['TRIAL_INFO']['NOTES'] = SUCCESS_KEY + ';PiG,CGM,CGM_ROT'
    enf_reader.write_enf(enf_data, enf_file.as_posix())
    # Pauses the script for 2 seconds
    time.sleep(1)
    # close file
    vicon.CloseTrial(TIMEOUT)
    # Pauses the script for 2 seconds
    time.sleep(1)
    return True

def update_subject_enf(path, note=None):
    enf_file = sorted(list(path.parent.glob(f"*.enf")))[-1]
    enf_data = enf_reader.read_enf(enf_file.as_posix())
    # update enf
    enf_data['SUBJECT_INFO']['NOTES'] = note
    enf_reader.write_enf(enf_data, enf_file.as_posix())

def process_session(subject_path):

    walk_files = sorted(
        x for x in subject_path.iterdir() if 'walk' in x.name.lower() and x.suffix.lower() == '.x1d')
    if len(walk_files) == 0:
        update_subject_enf(path=subject_path, note='')
        print('no walk files')
        return True

    # --------------
    # process static
    # --------------
    static_files = sorted(
        x for x in subject_path.iterdir() if 'static' in x.name.lower() and x.suffix.lower() == '.x1d')
    if len(static_files) == 0:
        update_subject_enf(path=subject_path, note='Error:No Static Trial')
        return False
    static_file = static_files[-1]
    success = static_pig_cgm(static_path=static_file)
    if not success:
        update_subject_enf(path=subject_path, note='Error:In Static File Processing')
        return False

    # --------------
    # process all other trials
    # --------------
    files = sorted(
        x for x in subject_path.iterdir()
        if 'static' not in x.name.lower() and 'walk' not in x.name.lower()
        and not x.with_suffix('').name.startswith('._')
        and x.suffix.lower() == '.x1d'
    )
    for file in files:
        dynamic_pig_cgm(file_path=file)

    # --------------
    # re-process static anc walk with rotation
    # --------------
    walk_files = sorted(
        x for x in subject_path.iterdir() if 'walk' in x.name.lower() and x.suffix.lower() == '.x1d'
        and not x.with_suffix('').name.startswith('._'))
    if len(walk_files) == 0:
        update_subject_enf(path=subject_path, note=SUCCESS_KEY + 'PiG,CGM')
        print('done')
        return True

    walk_file = walk_files[-1]
    dynamic_pig_cgm(file_path=walk_file)
    axis_error = sorted(list(walk_file.parent.glob(f"{walk_file.with_suffix('').name}*.enf")))[-1]
    axis_error = enf_reader.read_enf(axis_error.as_posix())
    axis_error = axis_error['TRIAL_INFO']['DESCRIPTION']
    if 'L' not in axis_error or ';R' not in axis_error:
        update_subject_enf(path=subject_path, note='Error: no axis error')
        return False

    # --------------
    # re-process static anc walk with rotation
    # --------------
    if not static_cgm_rot(static_file):
        update_subject_enf(path=subject_path, note='Error: static CGM_ROT')
        return False
    for file in files:
        dynamic_cgm_rot(file_path=file)
    dynamic_cgm_rot(file_path=walk_file)

    # update enf subject file
    update_subject_enf(path=subject_path, note=SUCCESS_KEY + ';PiG,CGM,CGM_ROT')
    time.sleep(5)
    print('subject done')
    return True

if __name__ == '__main__':

    batch_processing = True
    if batch_processing:

        start_processing = False
        vicon_path = Path(f'C:/vicontest/SSCData')
        for subject_path in vicon_path.iterdir():
            if not subject_path.is_dir():
                continue
            if 'MNO 298618 Revision T2 Retest' == subject_path.name:
                start_processing = True
            if not start_processing:
                continue
            for session_path in subject_path.iterdir():
                if not session_path.is_dir():
                    continue
                t0 = time.time()
                try:
                    process_session(session_path)
                    t1 = time.time()
                    print(f'>>> time taken: {round((t1 - t0) / 60, 2)}')
                except:
                    t1 = time.time()
                    print(f'>>> ERROR')

    else:

        subject_name = 'NP 263803 Contra T2' #, 'COC 348745 T2'
        subject_path = Path(f'C:/vicontest/SSCData/{subject_name}')
        for session_path in subject_path.iterdir():
            if not session_path.is_dir():
                continue
            process_session(session_path)
