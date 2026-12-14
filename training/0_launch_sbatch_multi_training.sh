#!/bin/bash

# Author :  Alberto Zancanaro <alberto.zancanaro@uni.lu>

# Launch a multi-training on a SLURM cluster : N training runs, each one with its own hyperparameters, submitted as N separate jobs.
# (For a single training use 0_launch_sbatch_single_training.sh)
#
# How it works :
# - The starting configs (./training/config/starting_config/) are selected as in the single training script.
# - The hyperparameters that change between runs are written in the multi config files (./training/config/multi_config/).
#   Each multi config file contains an array of tables, with one entry for each run. Entry i of every file is merged over the starting config of run i
#   (only the keys written in the entry change; nested tables are merged key by key; arrays are replaced as a whole). See 0_prepare_multi_config.py.
#   All the multi config files used must have the same number of entries.
# - An optional multi slurm config changes the SLURM parameters (time, mem, partition, qos) of each run. The parameters not written in it use the values of this script.
#   It is read with toml-cli (https://github.com/gnprice/toml-cli), that must be installed.
# - First the config files of ALL the runs are created and validated (0_prepare_config.py). Only if every run is valid, the jobs are submitted.
#   So an error in one run does not leave the other runs already in the queue.
# - Every run has its own random seed. The runs of the same multi-training share the same wandb group.
#
# Output folders :
#   ./training/config/training_config/hpc/<model_name>_multi_<id>/                  multi-training (= wandb group)
#   ./training/config/training_config/hpc/<model_name>_multi_<id>/<job_name>/       one run, with dataset.toml, model.toml, training.toml
#   where <job_name> = <model_name>_<seed>_r<ii> (ii = index of the run). The weights of the run are saved in model_weights/<job_name>/.
#
# Run it from the root of the repository :   bash ./training/0_launch_sbatch_multi_training.sh

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

# Set bash to exit immediately if any command fails (non-zero exit status)
set -e

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Settings (starting config, same meaning as in 0_launch_sbatch_single_training.sh)

dataset_config_name="dataset_hvEEGNet_V2" # Name of the dataset config file (without the .toml extension), located in ./training/config/starting_config/dataset/
filter=""                                 # If empty, no filter will be used. Options are :  bandpass, bandstop, highpass, lowpass, notch
model_name="hvEEGNet_V2"
training_config_name="training_hvEEGNet"  # Located in ./training/config/starting_config/train/
loss="elbo_soft_dtw"                      # Options : cross_entropy, nll, elbo, elbo_soft_dtw
optimizer="adamw_hvEEGNet"                # Options : adam, adamw, lbfgs, rmsprop, sgd, adamw_hvEEGNet
lr_scheduler="exponential_lr_hvEEGNet"    # If empty, no lr scheduler will be used. Options : cosine_annealing_lr, cosine_annealing_warm_restarts, cyclic_lr, exponential_lr, step_lr, exponential_lr_hvEEGNet
wandb_config_name="wandb_hvEEGNet_V2"     # If empty, no wandb will be used. Located in ./training/config/starting_config/train/

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Settings (multi config)

# Name of the multi config files (without the .toml extension), relative to ./training/config/multi_config/ (subfolders allowed, e.g. "exp_A/model").
# If empty, that config is the same for every run (the starting config).
multi_dataset_config_name=""
multi_filter_config_name=""
multi_model_config_name="model"
multi_training_config_name="training"
multi_loss_config_name=""
multi_optimizer_config_name=""
multi_lr_scheduler_config_name=""
multi_wandb_config_name=""
multi_slurm_config_name=""   # SLURM parameters of each run (keys : time, mem, partition, qos)

# Name of the multi-training (optional). It is the wandb group of the runs and the name of the folder with their config (./training/config/training_config/hpc/<name>/).
# If empty, an automatic name is used : <model_name>_multi_<random id>.
# If you reuse a name, the new runs are added to the same wandb group and folder as the previous ones (the run folders do not collide, each run has its own seed).
multi_group_name=""

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Case insensitive paths (same function of 0_launch_sbatch_single_training.sh)

# Return the path passed as argument with the case of its last component as written on disk (e.g. "./training/eegnet" -> "./training/EEGNet").
# If more files differ only by case, the exact match has the priority. If nothing matches, the path is returned unchanged (so the error shows the expected path).
resolve_case_insensitive() {
	if [ -z "$1" ] ; then
		echo "$1"
		return
	fi
	matches=$(find "$(dirname "$1")" -maxdepth 1 -iname "$(basename "$1")" 2>/dev/null)
	if echo "${matches}" | grep -qxF "$1" ; then
		echo "$1"
	elif [ -n "${matches}" ] ; then
		echo "${matches}" | head -n 1
	else
		echo "$1"
	fi
}

# Path of a multi config file from its name (empty name = empty path)
multi_config_path() {
	if [ -z "$1" ] ; then
		echo ""
	else
		resolve_case_insensitive "./training/config/multi_config/$1.toml"
	fi
}

# Resolve the folder of the model and use its name as model_name (used for the job name, the log folder and the script name)
model_folder=$(resolve_case_insensitive "./training/${model_name}")
model_name=$(basename "${model_folder}")

# Slurm (default values, used for every run unless the multi slurm config changes them)
partition="gpu" # l40s, hopper, gpu, batch
qos=""          # If empty, it is selected from the partition (see get_qos). A qos written in the multi slurm config has the priority.
mem="25G"
time="00:10:00"
output="./training/logs/${model_name}/%j_std_%x.txt"
error="./training/logs/${model_name}/%j_err_%x.txt"

# Script that will be launched with sbatch. Selected based on the model name.
script_name=$(resolve_case_insensitive "${model_folder}/train_${model_name}.sh")

# Qos of a partition (specific for the HPC cluster used)
get_qos() {
	case "$1" in
		l40s)      echo "besteffort" ;;
		hopper)    echo "iris-hopper" ;;
		gpu|batch) echo "normal" ;;
		*)         echo "INVALID PARTITION $1" >&2 ; return 1 ;;
	esac
}

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Paths of the starting config files

path_dataset_config=$(resolve_case_insensitive "./training/config/starting_config/dataset/${dataset_config_name}.toml")
path_model_config=$(resolve_case_insensitive "./training/config/starting_config/model/${model_name}.toml")
path_training_config=$(resolve_case_insensitive "./training/config/starting_config/train/${training_config_name}.toml")
path_loss_config=$(resolve_case_insensitive "./training/config/starting_config/train/loss/${loss}.toml")
path_optimizer_config=$(resolve_case_insensitive "./training/config/starting_config/train/optimizer/${optimizer}.toml")
path_dataloader_config="" # Not needed because the batch size is specified in the training config file

path_filter_config=""
if [ -n "$filter" ] ; then
	path_filter_config=$(resolve_case_insensitive "./training/config/starting_config/dataset/filter/${filter}.toml")
fi

path_lr_scheduler_config=""
if [ -n "$lr_scheduler" ] ; then
	path_lr_scheduler_config=$(resolve_case_insensitive "./training/config/starting_config/train/lr_scheduler/${lr_scheduler}.toml")
fi

path_wandb_config=""
if [ -n "$wandb_config_name" ] ; then
	path_wandb_config=$(resolve_case_insensitive "./training/config/starting_config/train/${wandb_config_name}.toml")
fi

# Paths of the multi config files
path_multi_dataset_config=$(multi_config_path "${multi_dataset_config_name}")
path_multi_filter_config=$(multi_config_path "${multi_filter_config_name}")
path_multi_model_config=$(multi_config_path "${multi_model_config_name}")
path_multi_training_config=$(multi_config_path "${multi_training_config_name}")
path_multi_loss_config=$(multi_config_path "${multi_loss_config_name}")
path_multi_optimizer_config=$(multi_config_path "${multi_optimizer_config_name}")
path_multi_lr_scheduler_config=$(multi_config_path "${multi_lr_scheduler_config_name}")
path_multi_wandb_config=$(multi_config_path "${multi_wandb_config_name}")
path_multi_slurm_config=$(multi_config_path "${multi_slurm_config_name}")

# toml-cli is needed only to read the slurm parameters
if [ -n "${path_multi_slurm_config}" ] && ! command -v toml > /dev/null 2>&1 ; then
	echo "ERROR : a multi slurm config is used, but toml-cli (command toml) is not installed. See https://github.com/gnprice/toml-cli"
	exit 1
fi

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Folders

# Name of the multi-training, also the wandb group of the runs. If not specified in the settings, automatic name with a random positive id.
if [ -n "${multi_group_name}" ] ; then
	multi_name="${multi_group_name}"
else
	multi_id=$(( ((RANDOM << 15) | RANDOM) + 1 ))
	multi_name="${model_name}_multi_${multi_id}"
fi
path_multi_folder="./training/config/training_config/hpc/${multi_name}/"

# Remember if the folder already exists (a reused name), so that a failed launch does not delete the config of the previous runs
if [ -d "${path_multi_folder}" ] ; then
	multi_folder_existed=1
else
	multi_folder_existed=0
fi

# Temporary folder for the merged starting config of every run (deleted at the end)
path_tmp_folder=$(mktemp -d)

# At exit : delete the temporary folder. If the jobs were not submitted (an error before the submission), delete also the config created by this launch
# (the whole multi-training folder if it is new, only the run folders of this launch if the folder already existed).
validation_ok=0
created_run_folder_list=()
cleanup() {
	rm -rf "${path_tmp_folder}"
	if [ "${validation_ok}" -eq 0 ] ; then
		if [ "${multi_folder_existed}" -eq 0 ] ; then
			rm -rf "${path_multi_folder}"
		else
			for path_created in "${created_run_folder_list[@]}" ; do
				rm -rf "${path_created}"
			done
		fi
		echo "No job submitted (error during the preparation of the config files)."
	fi
}
trap cleanup EXIT

mkdir -p "${path_multi_folder}"

# Folder for the SLURM logs (sbatch does not create it, and without it the job fails without any message)
mkdir -p "./training/logs/${model_name}"

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Merge the multi config over the starting config (one folder for each run inside the temporary folder)

python ./training/0_prepare_multi_config.py\
	--path_dataset_config="${path_dataset_config}"\
	--path_filter_config="${path_filter_config}"\
	--path_model_config="${path_model_config}"\
	--path_training_config="${path_training_config}"\
	--path_loss_config="${path_loss_config}"\
	--path_optimizer_config="${path_optimizer_config}"\
	--path_dataloader_config="${path_dataloader_config}"\
	--path_lr_scheduler_config="${path_lr_scheduler_config}"\
	--path_wandb_config="${path_wandb_config}"\
	--path_multi_dataset_config="${path_multi_dataset_config}"\
	--path_multi_filter_config="${path_multi_filter_config}"\
	--path_multi_model_config="${path_multi_model_config}"\
	--path_multi_training_config="${path_multi_training_config}"\
	--path_multi_loss_config="${path_multi_loss_config}"\
	--path_multi_optimizer_config="${path_multi_optimizer_config}"\
	--path_multi_lr_scheduler_config="${path_multi_lr_scheduler_config}"\
	--path_multi_wandb_config="${path_multi_wandb_config}"\
	--path_multi_slurm_config="${path_multi_slurm_config}"\
	--wandb_group="${multi_name}"\
	--path_output_folder="${path_tmp_folder}"

n_runs=$(find "${path_tmp_folder}" -mindepth 1 -maxdepth 1 -type d -name 'run_*' | wc -l | tr -d ' ')

# Path of a merged config of a run, or empty string if that config is not used (e.g. no filter)
run_config_path() {
	if [ -f "$1/$2.toml" ] ; then
		echo "$1/$2.toml"
	else
		echo ""
	fi
}

# Value of a key of the slurm config of a run, or the default value if the key is not written (or the run has no slurm config)
# Both behaviours of toml-cli for a missing key (error or empty output) give the default value.
get_slurm_value() {
	local path_run_slurm="$1" key="$2" default_value="$3" value=""
	if [ -f "${path_run_slurm}" ] ; then
		value=$(toml get -r "${path_run_slurm}" "${key}" 2>/dev/null) || value=""
	fi
	if [ -z "${value}" ] || [ "${value}" = "null" ] ; then
		value="${default_value}"
	fi
	echo "${value}"
}

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Loop 1 : create and validate the config files of every run (nothing is submitted yet)

job_name_list=()
partition_list=()
qos_list=()
mem_list=()
time_list=()
for (( idx_run = 0 ; idx_run < n_runs ; idx_run++ )) ; do
	idx_str=$(printf '%02d' "${idx_run}")
	path_run_tmp="${path_tmp_folder}/run_${idx_str}"

	# Random positive seed of the run
	seed=$(( ((RANDOM << 15) | RANDOM) + 1 ))

	# Job name (modify as needed). It is also the name of the folder of the run, and of the folder of its weights.
	job_name="${model_name}_${seed}_r${idx_str}"
	job_name_list+=("${job_name}")

	path_new_location="${path_multi_folder}${job_name}/"
	mkdir -p "${path_new_location}"
	created_run_folder_list+=("${path_new_location}")

	echo "%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%"
	echo "Run ${idx_str} / $(printf '%02d' $(( n_runs - 1 ))) : ${job_name} (seed ${seed})"

	python ./training/0_prepare_config.py\
		--path_dataset_config="$(run_config_path "${path_run_tmp}" dataset)"\
		--path_filter_config="$(run_config_path "${path_run_tmp}" filter)"\
		--path_model_config="$(run_config_path "${path_run_tmp}" model)"\
		--path_training_config="$(run_config_path "${path_run_tmp}" training)"\
		--path_loss_config="$(run_config_path "${path_run_tmp}" loss)"\
		--path_optimizer_config="$(run_config_path "${path_run_tmp}" optimizer)"\
		--path_dataloader_config="$(run_config_path "${path_run_tmp}" dataloader)"\
		--path_lr_scheduler_config="$(run_config_path "${path_run_tmp}" lr_scheduler)"\
		--path_wandb_config="$(run_config_path "${path_run_tmp}" wandb)"\
		--path_output_folder="${path_new_location}"\
		--seed="${seed}"

	# SLURM parameters of the run (default values of this script, changed by the multi slurm config). Read here so an invalid partition stops the script before any submission.
	path_run_slurm="${path_run_tmp}/slurm.toml"
	partition_run=$(get_slurm_value "${path_run_slurm}" partition "${partition}")
	qos_run=$(get_slurm_value "${path_run_slurm}" qos "${qos}")
	if [ -z "${qos_run}" ] ; then
		qos_run=$(get_qos "${partition_run}")
	fi
	partition_list+=("${partition_run}")
	qos_list+=("${qos_run}")
	mem_list+=("$(get_slurm_value "${path_run_slurm}" mem "${mem}")")
	time_list+=("$(get_slurm_value "${path_run_slurm}" time "${time}")")
done

# Every run is valid : from here the config files of the multi-training are kept
validation_ok=1

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Print settings (mostly for debugging purposes)

echo "%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%"
echo "Variable (SHELL SCRIPT 0_launch_sbatch_multi_training.sh) values:"
echo "multi-training (wandb group) : ${multi_name}"
echo "number of runs               : ${n_runs}"
echo "script_name                  : ${script_name}"
echo "path_multi_folder            : ${path_multi_folder}"
echo "Starting config :"
echo "path_dataset_config          : ${path_dataset_config}"
echo "path_filter_config           : ${path_filter_config}"
echo "path_model_config            : ${path_model_config}"
echo "path_training_config         : ${path_training_config}"
echo "path_loss_config             : ${path_loss_config}"
echo "path_optimizer_config        : ${path_optimizer_config}"
echo "path_dataloader_config       : ${path_dataloader_config}"
echo "path_lr_scheduler_config     : ${path_lr_scheduler_config}"
echo "path_wandb_config            : ${path_wandb_config}"
echo "Multi config :"
echo "path_multi_dataset_config    : ${path_multi_dataset_config}"
echo "path_multi_filter_config     : ${path_multi_filter_config}"
echo "path_multi_model_config      : ${path_multi_model_config}"
echo "path_multi_training_config   : ${path_multi_training_config}"
echo "path_multi_loss_config       : ${path_multi_loss_config}"
echo "path_multi_optimizer_config  : ${path_multi_optimizer_config}"
echo "path_multi_lr_scheduler_config : ${path_multi_lr_scheduler_config}"
echo "path_multi_wandb_config      : ${path_multi_wandb_config}"
echo "path_multi_slurm_config      : ${path_multi_slurm_config}"
echo "%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%"

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# Loop 2 : submit the jobs

for (( idx_run = 0 ; idx_run < n_runs ; idx_run++ )) ; do
	idx_str=$(printf '%02d' "${idx_run}")
	job_name="${job_name_list[${idx_run}]}"
	path_new_location="${path_multi_folder}${job_name}/"
	partition_run="${partition_list[${idx_run}]}"
	qos_run="${qos_list[${idx_run}]}"
	mem_run="${mem_list[${idx_run}]}"
	time_run="${time_list[${idx_run}]}"

	echo "Submit run ${idx_str} : ${job_name} (partition ${partition_run}, qos ${qos_run}, mem ${mem_run}, time ${time_run})"

	sbatch  --job-name="${job_name}"\
			--partition="${partition_run}"\
			--qos="${qos_run}"\
			--mem="${mem_run}"\
			--time="${time_run}"\
			--output="${output}"\
			--error="${error}"\
			"${script_name}"\
				"${path_new_location}dataset.toml"\
				"${path_new_location}model.toml"\
				"${path_new_location}training.toml"
done

echo "%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%"
echo "${n_runs} jobs submitted. Config files in ${path_multi_folder}"
