from pathlib import Path
import os
import xml.etree.ElementTree as ET
from pathlib import Path


def check_pipeline_failure(path: str, trial_name: str):
    """Parses the Nexus .History file to find exactly which pipeline process failed."""

    history_file = Path(f"{path.with_suffix('')}.history")

    if not history_file.exists():
        print("No .History file found. Nexus may not have even started the pipeline.")
        return

    print(f"\nScanning Nexus History for errors: {history_file.name}")

    try:
        tree = ET.parse(history_file)
        root = tree.getroot()

        found_errors = False

        # Iterate through all pipeline Runs in the file
        for run in root.findall(".//Run"):
            # Try to grab the start date for context
            date_param = run.find(".//Parameters/Param[@name='Start Date']")
            run_date = date_param.get("value") if date_param is not None else "Unknown Date"

            # Look at every specific operation (e.g., "Run Python Operation")
            for sub_op in run.findall(".//OperationSubType"):
                op_name = sub_op.get("name", "Unknown Operation")

                # Scan all output lines dumped into the Param tags
                for param in sub_op.findall(".//Param"):
                    param_text = param.get("name", "")

                    # If Vicon logged an error, it appears here
                    if "Error:" in param_text:
                        if not found_errors:
                            print("\n" + "=" * 60)
                            print("❌ PIPELINE ERRORS FOUND IN HISTORY")
                            print("=" * 60)
                            found_errors = True

                        print(f"[{run_date}] Operation: {op_name}")
                        print(f"Details: {param_text}")
                        print("-" * 60)

        if not found_errors:
            print("✅ No explicit errors found in the History file.")

    except Exception as e:
        print(f"Could not parse History file: {e}")




