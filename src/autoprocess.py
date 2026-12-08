from pathlib import Path
import time

from src import enf_reader
from Pipelines import gap_fill_pipeline
from viconnexusapi import ViconNexus

# 1. Initialize the connection to the running Vicon Nexus application
vicon = ViconNexus.ViconNexus()

# Option 2: Forward slashes everywhere (Windows Python understands this perfectly)
SUCCESS_KEY = 'baio:ProcessedV2.012'
TIMEOUT = 600000
MACRO_PATH = ""

def process_static(session_path):

    try:
        static_path = [
            x for x in session_path.iterdir()
            if 'static' in x.name.lower()
               and 'pose' not in x.name.lower()
               and x.name.endswith('.x1d')
        ][-1]
    except IndexError:
        print(f'{subject_path}: No static data')
        return False

    # model static file
    print(f"{static_path.with_suffix('')} > Running static pipeline...")
    # check enf if force plate are activated
    enf_file = sorted(list(static_path.parent.glob(f"{static_path.with_suffix('').name}*.enf")))[-1]
    enf_data = enf_reader.read_enf(enf_file.as_posix())
    if 'NOTES' in enf_data['TRIAL_INFO']:
        if enf_data['TRIAL_INFO']['NOTES'] != SUCCESS_KEY:
            return True

    vicon.OpenTrial(str(static_path.with_suffix('')), TIMEOUT)
    time.sleep(2)
    vicon.RunPipeline('baio_Static', "", TIMEOUT)
    time.sleep(2)
    vicon.CloseTrial(TIMEOUT)
    time.sleep(2)
    enf_data['TRIAL_INFO']['NOTES'] = SUCCESS_KEY
    enf_reader.write_enf(enf_data, enf_file.as_posix())

    return True

def process_trial(file_path):

    # check enf if force plate are activated
    enf_file = sorted(list(file_path.parent.glob(f"{file_path.with_suffix('').name}*.enf")))[-1]
    enf_data = enf_reader.read_enf(enf_file.as_posix())
    # check if file should be processed
    if 'NOTES' in enf_data['TRIAL_INFO']:
        if enf_data['TRIAL_INFO']['NOTES'] == SUCCESS_KEY:
            return True
    # check if c3d sould be labeled invalid
    if 'DESCRIPTION' in enf_data['TRIAL_INFO']:
        if enf_data['TRIAL_INFO']['DESCRIPTION'] in ['NS']:
            return True
        elif 'PC' in enf_data['TRIAL_INFO']['DESCRIPTION']:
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
    print(f"{file_path.with_suffix('')} > Running pipeline...")
    # 4. Call RunPipeline with all three arguments
    vicon.SetTrialRegionOfInterest(1, vicon.GetFrameCount() - 1)
    time.sleep(2)
    vicon.RunPipeline('baio_Reconstruct', MACRO_PATH, TIMEOUT)
    time.sleep(2)
    vicon.RunPipeline('baio_Label', MACRO_PATH, TIMEOUT)
    time.sleep(2)
    vicon.RunPipeline('baio_FillGaps', MACRO_PATH, TIMEOUT)
    time.sleep(2)
    vicon.RunPipeline('baio_FilterMdlSave', MACRO_PATH, TIMEOUT)
    # update enf
    enf_data['TRIAL_INFO']['NOTES'] = SUCCESS_KEY
    enf_reader.write_enf(enf_data, enf_file.as_posix())
    # Pauses the script for 2 seconds
    time.sleep(2)
    # close file
    vicon.CloseTrial(TIMEOUT)
    # Pauses the script for 2 seconds
    time.sleep(2)
    return True

def update_subject_enf(path, note=None):
    enf_file = sorted(list(path.parent.glob(f"*.enf")))[-1]
    enf_data = enf_reader.read_enf(enf_file.as_posix())
    # update enf
    enf_data['SUBJECT_INFO']['NOTES'] = note
    enf_reader.write_enf(enf_data, enf_file.as_posix())

def process_session(subject_path, walk_only=True):

    # process static
    if not process_static(session_path=subject_path):
        return False
    # process walk
    walk_file = sorted([x for x in subject_path.glob('*Walk*.x1d')])
    if len(walk_file) == 0:
        update_subject_enf(path=subject_path, note='Error:No walking trial')
        return False
    # process all trial
    walk_feedback = process_trial(file_path=walk_file[-1])
    # apply tibia rotation
    #   TODO
    # process other files
    if not walk_only:
        files = [x for x in subject_path.glob('*/*(W|w)alk*.x1d')]
        for file in files:
            if file.with_suffix('').name.startswith('._'):
                continue
            process_trial(file_path=file)
    # update enf subject file
    update_subject_enf(path=subject_path, note='Done:Walking done')
    time.sleep(10)

if __name__ == '__main__':

    for subject_path in Path('C:/vicontest/SSCData').iterdir():
        if not subject_path.is_dir():
            continue
        for session_path in subject_path.iterdir():
            if not session_path.is_dir():
                continue
            process_session(session_path)