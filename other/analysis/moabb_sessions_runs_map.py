"""
Download one subject for every moabb dataset and save the names of its sessions and runs in a json file.

Different moabb datasets use different names for sessions and runs (e.g. "0train"/"1test", "0"/"1", "session_1", ...).
This script builds a map with these names so they are known before training.

Output json structure:
{
    "datasets" : {
        "BNCI2014_001" : {
            "subject"     : 1,                          # subject used to read the names
            "n_subjects"  : 9,
            "paradigm"    : "imagery",
            "sfreq"       : 250.0,
            "sessions"    : {"0train" : ["0", "1", ...], "1test" : [...]},
        },
        ...
    },
    "errors" : {"SomeDataset" : "error message", ...}
}

Load it in python with:
    import json
    with open(path_json) as f : sessions_runs_map = json.load(f)
    sessions_runs_map["datasets"]["BNCI2014_001"]["sessions"]

Example of usage (on the HPC run it inside a SLURM job/interactive session, not on the access node):
    python other/analysis/moabb_sessions_runs_map.py --path_save ./moabb_sessions_runs_map.json
    python other/analysis/moabb_sessions_runs_map.py --datasets BNCI2014_001 Cho2017 --path_save ./map.json

The datasets are downloaded inside ${SCRATCH}/mne_data (change with --download_dir).
The json is updated after each dataset, so if the job is killed it can be relaunched: datasets already in the json are skipped (use --overwrite to redo them).
Datasets that failed in a previous launch are tried again, unless --skip_errors is given.

Each dataset is processed in its own child process. If it runs out of memory (the OS kills it) or takes longer than --timeout,
only that dataset is recorded as an error and the script moves on to the next one.
"""

import argparse
import json
import multiprocessing
import os
import queue
import time
import traceback

import moabb
from moabb.datasets.utils import dataset_dict

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

def parse_args() :
    parser = argparse.ArgumentParser(description = "Download one subject per moabb dataset and save the names of sessions and runs in a json file.")
    parser.add_argument("--path_save", type = str, default = "./moabb_sessions_runs_map.json", help = "Path of the output json file.")
    parser.add_argument("--download_dir", type = str, default = None, help = "Where moabb/MNE downloads the data. Default: ${SCRATCH}/mne_data.")
    parser.add_argument("--datasets", type = str, nargs = "+", default = None, help = "Names of the datasets to process (class names, e.g. BNCI2014_001). Default: all moabb datasets.")
    parser.add_argument("--overwrite", action = "store_true", help = "Process again the datasets already present in the json.")
    parser.add_argument("--skip_errors", action = "store_true", help = "Skip the datasets that failed in a previous launch (listed in the errors of the json).")
    parser.add_argument("--timeout", type = float, default = 3600, help = "Maximum time (seconds) for a single dataset before it is stopped and recorded as an error. Default: 3600.")
    return parser.parse_args()


def get_download_dir(download_dir) :
    if download_dir is not None : return download_dir

    scratch = os.environ.get("SCRATCH")
    if scratch is None : raise ValueError("The SCRATCH environment variable is not defined. Pass --download_dir explicitly.")

    return os.path.join(scratch, "mne_data")


def load_existing_map(path_save) :
    if os.path.isfile(path_save) :
        with open(path_save) as f : return json.load(f)
    return {"datasets" : {}, "errors" : {}}


def save_map(sessions_runs_map, path_save) :
    # Write to a temporary file and then rename it, so the json is never left half-written if the job is killed.
    tmp_path = path_save + ".tmp"
    with open(tmp_path, "w") as f : json.dump(sessions_runs_map, f, indent = 4)
    os.replace(tmp_path, path_save)


def get_sessions_runs(dataset) :
    """
    Download the first subject of the dataset and return the info about its sessions and runs.
    """

    subject = dataset.subject_list[0]
    data = dataset.get_data(subjects = [subject])  # {subject : {session : {run : raw}}}

    sessions = {}
    sfreq = None
    for session_name, runs in data[subject].items() :
        sessions[str(session_name)] = [str(run_name) for run_name in runs.keys()]
        if sfreq is None and len(runs) > 0 : sfreq = float(next(iter(runs.values())).info["sfreq"])

    return dict(
        subject    = int(subject),
        n_subjects = len(dataset.subject_list),
        paradigm   = getattr(dataset, "paradigm", None),
        sfreq      = sfreq,
        sessions   = sessions,
    )


def worker(name, download_dir, result_queue) :
    """
    Run in a child process: download the first subject of a dataset and put the result in the queue.
    """
    moabb.utils.set_download_dir(download_dir)
    moabb.set_log_level("ERROR")

    try :
        info = get_sessions_runs(dataset_dict[name]())
        result_queue.put(("ok", info))
    except Exception as e :
        traceback.print_exc()
        result_queue.put(("error", "{}: {}".format(type(e).__name__, e)))


def process_dataset_in_child(ctx, name, download_dir, timeout) :
    """
    Process a dataset in a separate process, so that a crash (e.g. out of memory) or a hang does not stop the whole script.
    Returns ("ok", info) or ("error", message).
    """
    result_queue = ctx.Queue()
    process = ctx.Process(target = worker, args = (name, download_dir, result_queue))
    process.start()
    t_start = time.time()

    # Poll the queue instead of joining first: the child may block until its result is read.
    result = None
    while result is None :
        try :
            result = result_queue.get(timeout = 5)
        except queue.Empty :
            if not process.is_alive() :
                # The child died without sending a result (e.g. killed by the OS for out of memory)
                try : result = result_queue.get(timeout = 1)
                except queue.Empty :
                    exitcode = process.exitcode
                    hint = " (SIGKILL, usually out of memory)" if exitcode == -9 else ""
                    result = ("error", "Child process died with exit code {}{}".format(exitcode, hint))
            elif time.time() - t_start > timeout :
                process.kill()
                result = ("error", "Timeout: stopped after {:.0f} s".format(timeout))

    process.join()
    return result

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

def main() :
    args = parse_args()

    download_dir = get_download_dir(args.download_dir)
    os.makedirs(download_dir, exist_ok = True)
    moabb.utils.set_download_dir(download_dir)
    moabb.set_log_level("ERROR")
    print("Download directory : {}".format(download_dir))

    path_dir = os.path.dirname(os.path.abspath(args.path_save))
    os.makedirs(path_dir, exist_ok = True)

    # Datasets to process (fake datasets are only for testing)
    all_datasets = {name : cls for name, cls in sorted(dataset_dict.items()) if not name.startswith("Fake")}
    if args.datasets is not None :
        unknown = [name for name in args.datasets if name not in all_datasets]
        if len(unknown) > 0 : raise ValueError("Unknown datasets: {}. Available: {}".format(unknown, list(all_datasets.keys())))
        all_datasets = {name : all_datasets[name] for name in args.datasets}

    sessions_runs_map = load_existing_map(args.path_save)

    # "spawn" starts each child from a clean interpreter, so memory used by a dataset is fully released when its process ends.
    ctx = multiprocessing.get_context("spawn")

    for i, name in enumerate(all_datasets) :
        print("[{}/{}] {}".format(i + 1, len(all_datasets), name), flush = True)

        if name in sessions_runs_map["datasets"] and not args.overwrite :
            print("\tAlready in the json, skipped")
            continue

        if name in sessions_runs_map["errors"] and args.skip_errors :
            print("\tFailed in a previous launch, skipped (--skip_errors)")
            continue

        # Some datasets can fail (server down, credentials needed, moabb bugs, out of memory, ...). Keep going with the others.
        status, payload = process_dataset_in_child(ctx, name, download_dir, args.timeout)
        if status == "ok" :
            sessions_runs_map["datasets"][name] = payload
            sessions_runs_map["errors"].pop(name, None)
            for session_name, runs in payload["sessions"].items() : print("\tsession {} -> runs {}".format(session_name, runs))
        else :
            sessions_runs_map["errors"][name] = payload
            print("\tERROR {}".format(payload))

        save_map(sessions_runs_map, args.path_save)

    print("Done. {} datasets saved, {} errors. Json: {}".format(len(sessions_runs_map["datasets"]), len(sessions_runs_map["errors"]), args.path_save))


if __name__ == "__main__" :
    main()
