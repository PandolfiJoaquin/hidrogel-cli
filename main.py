import argparse
import os
import pathlib
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path

from src import hidrogel_pipeline

AMOUNT_OF_STEPS = 5

def validate_steps_to_run(steps_to_run: list[int]) -> None:
    if steps_to_run != sorted(steps_to_run):
        raise ValueError("steps must be run in order")
    if len(steps_to_run) != len(set(steps_to_run)):
        raise ValueError("steps can only be run once per execution")
    if any(step < 1 or step > AMOUNT_OF_STEPS for step in steps_to_run):
        raise ValueError(f"steps must be between 1 and {AMOUNT_OF_STEPS}")

Step = Callable[[Namespace], None]

def main(args: Namespace):
    Path(args.outputs_folder).mkdir(parents=True, exist_ok=True)

    steps_to_run = args.run_steps
    validate_steps_to_run(steps_to_run)

    steps: list[tuple[Step, list[str]]] = [ # callable step + filenames needed to run that step
        (hidrogel_pipeline.preprocess,[]),
        (hidrogel_pipeline.extract_features,["preprocessed.tif"]),
        (hidrogel_pipeline.extract_velocities,["features.csv"]),
        (hidrogel_pipeline.calculate_velocity_field,["velocities.csv"]),
        (hidrogel_pipeline.transition_velocity_area,["velocities.csv", "velocity_field.npz"])
    ]
    pipeline = [steps[i]
        for i in range(AMOUNT_OF_STEPS)
        if (i+1) in steps_to_run]

    for step, requirement in pipeline:
        if requirement:
            check_file_exists(requirement, args.outputs_folder)
        print(f"Running step {step.__name__}")
        step(args)



def check_file_exists(filenames: list[str], folder: Path):
    for filename in filenames:
        path = os.path.join(folder, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found: {path}")





if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Command line  tool for hidrogel videos analysis')
    _ = parser.add_argument("-f", "--filepath", required=True, help='path to the file being analized', type=pathlib.Path)
    _ = parser.add_argument("-o", "--outputs-folder", required=False, help='folder used to save the intermediate and final results. The default is to use an outputs folder', type=pathlib.Path, default="outputs/")
    _ = parser.add_argument("-fps", "--fps", required=True, help='frames per second at which the video was captured', type=float)
    _ = parser.add_argument("-pxmm", "--px-per-mm", required=True, help='camera calibration: how many pixels of the '+
        'image correspond to one millimeter in the silo. Together with --fps it converts velocities from px/frame into '+
        'mm/s. It depends on the camera position, so it has to be measured again whenever the setup moves: a wrong '+
        'value is not an error, it silently rescales every velocity the pipeline reports', type=float)
    _ = parser.add_argument("-s", "--start-at-frame", required=False, help='skip up to this frame in the video', type=int, default=0)
    _ = parser.add_argument("-ct", "--cut-top", required=False, help='cut this amount of pixels from the top '+
        'on each frame of the video', type=int, default=0)
    _ = parser.add_argument("-cb", "--cut-bottom", required=False, help='cut this amount of pixels from the bottom '+
        'on each frame of the video', type=int, default=0)
    _ = parser.add_argument("-d", "--debug", required=False, help='enables the rendering of plots during the data processing. ' +
        'Its good to check if the different steps are working correctly or to see in which step data is getting corrupted', action='store_true')
    _ = parser.add_argument(
        "--run-steps",
        type=lambda x: [int(v) for v in x.split(",")],
        help=(
            "Select which pipeline steps to run by numeric ID. The default is to run all steps in the pipeline but to help saving time when modifying or debugging the pipeline, "
            "you can run the specifics steps you want to test. Each step saves its results on a file so that when running the next step in isolation, it has all it needs to continue working from there. "
            "Each ID maps to a specific step and may require certain preconditions. "
            "Mapping: "
            "1=Preprocess (background removal and contrast). "
            "2=Feature detection. "
            "3=Build trajectories and extract their velocities. "
            "4=Velocity field for each frame. "
            '5=Transition regime thresholds and the area in "transition velocity". '
            "Example: --run-steps 2,3 would run the step 2 using the last output from 1, and then 3 with the new file. Beware that now the outputs from 4 and 5 will not correspond to the last data outputed from 3"),
        default=[1,2,3,4,5]
)
    args = parser.parse_args()
    main(args)
