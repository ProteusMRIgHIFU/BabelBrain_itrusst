# TUS_SensitivityAnalysis BabelBrain

Author: Samuel Pichardo, Ph.D. University of Calgary
Date: Nov 30, 2026

## Preparations
* Clone this repository **with the `--recursive` option**:
  ```
  git clone --recursive https://github.com/ProteusMRIgHIFU/TUS_SensitivityAnalysis.git
  ```
  [BabelBrain](https://github.com/ProteusMRIgHIFU/BabelBrain) is included as a git submodule in the `BabelBrain/` folder, pinned to release `v0.8.9`, and `--recursive` makes sure its code is downloaded too. If you already cloned without `--recursive` (the `BabelBrain/` folder is empty), run inside the repository:
  ```
  git submodule update --init --recursive
  ```
  No other BabelBrain installation is needed; `Code.py` adds `BabelBrain/` to the Python path automatically.
* Create an environment based on one of the YAML files provided in the `BabelBrain/` folder (`environment_*.yml`, there are for Windows, macOS and Linux)
* Prepare an input YAML file with the required inputs (mostly output paths). There is an [example](ExampleInput.yaml) provided here.
* Activate environment
* Run Benchmark with `python RUN_BENCH_BABELBRAIN.py Input.yaml`

## Execution
Total execution should take a couple of hours max. (using a Apple M3 Max as reference)

In the `BaseDir` directory, CSV/Excel and plot files will be generated using the `InFix` as identifier.
