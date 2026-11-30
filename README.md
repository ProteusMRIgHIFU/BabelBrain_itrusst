# TUS_SensitivityAnalysis BabelBrain

Author: Samuel Pichardo, Ph.D. University of Calgary
Date: Nov 30, 2026

## Preparations
* Clone [BabelBrain](https://github.com/ProteusMRIgHIFU/BabelBrain) and checkout tag 'v0.8.9'
* Create an environment based on one of the provided YAML files for Babelbrain (there are for Windows, macOS and Linux)
* Prepare an input YAML file with the required inputs (mostly output paths). There is an [example](ExampleInput.yaml) provided here.
* Activate environment
* Run Benchmark with `python RUN_BENCH_BABELBRAIN.py Input.yaml`

## Execution
Total execution should take a couple of hours max. (using a Apple M3 Max as reference)

In the `BaseDir` directory, CSV/Excel and plot files will be generated using the `InFix` as identifier.
