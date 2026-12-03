

# The function `download-project-runs-metrics` is provided by the jade package

# Create list with the project names to download the metrics for. The project names are the same as the ones used in the training runs.
list_project_names=(
	"EEGNet_pooling_d2a"
	"EEGNet_pooling_HGD"
	"EEGNet_pooling_Cho2017"
	"EEGNet_pooling_Wu2020"
	"EEGNet_pooling_Ofner2017"
	"EEGNet_pooling_Tavakolan2017"
)

for project_name in "${list_project_names[@]}"; do
	echo "Downloading metrics for project: ${project_name}"
	download-project-runs-metrics\
		--entity "alberto_zancanaro_academic"\
		--project "${project_name}"\
		--path_save "./analysis/metrics_paper/${project_name}.json"\
		--timeout 600
done
