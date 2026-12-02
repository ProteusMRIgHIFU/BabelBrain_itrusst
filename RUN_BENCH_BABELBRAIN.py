'''
Execute BabelBrain Benchmark tests
Author: Samuel Pichardo, Ph.D. University of Calgary
Date: Nov 30, 2026

Runs the full tissue-property sensitivity analysis (see Code.BENCHMARKS):
Benchmark 1 (water + brain slab) and Benchmark 2 (water + skull shell + brain),
each at 6 and 9 points per wavelength, followed by the reports (figures plus
xlsx/csv tables) for each of the four combinations. Cases already computed are
skipped, so an interrupted run can be resumed by running the same command again.

Tissue properties are downloaded from the ITRUSST properties repository
(https://github.com/ITRUSST/itrusst_properties), at the release tag of the
requested version.

Prepare a YAML file with the input fields below (see ExampleInput.yaml):

PropertiesVersion: '0.2.2'                  # ITRUSST tissue properties version (required)
BasesDir: '/path/to/Benchmarks'             # results, reports and BENCH_INPUT.h5
TempDataOutDir: '/path/to/Benchmarks/OutputDir'  # BabelBrain scratch files
InFix: 'Oct28_2026'                         # label for result folders/reports
ComputingDevice: 'M3'                       # GPU name (substring match)
COMPUTING_BACKEND: 3  #1 for CUDA, 2 for OpenCL, 3 for Metal, 4 for MLX
Frequency: 500.0e+3                         # Hz (write e+3, not e3)
# PropertiesSource: '/path/to/bounds.csv'   # optional: local file instead of download

Then run script with

  python RUN_BENCH_BABELBRAIN.py InputParams.yaml
'''
import yaml
import Code
from pprint import pprint
import argparse

def main():
    '''
    Command-line entry point: read the input YAML and run all benchmarks and reports.

    Loads the requested tissue property version first (in ``Code.BENCHMARKS``),
    so a wrong version fails before any simulation, and prints the table used.
    '''

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('InputYAML')
    a = ap.parse_args()
    print(a)

    with open(a.InputYAML) as f:
        Inputs=yaml.safe_load(f)

    print('Inputs:')
    pprint(Inputs)

    if 'PropertiesVersion' not in Inputs:
        raise SystemExit('The input YAML must set PropertiesVersion, the ITRUSST tissue properties '
                         'version to run (e.g. PropertiesVersion: \'0.2.2\').')

    BENCH=Code.BENCHMARKS(PropertiesVersion=Inputs['PropertiesVersion'],
                        BasesDir=Inputs['BasesDir'],
                        TempDataOutDir=Inputs['TempDataOutDir'],
                        InFix=Inputs['InFix'],
                        PropertiesSource=Inputs.get('PropertiesSource',None),
                        ComputingDevice=Inputs['ComputingDevice'],
                        COMPUTING_BACKEND=Inputs['COMPUTING_BACKEND'],
                        Frequency=float(Inputs['Frequency']))

    print('Tissue properties version',BENCH.PropertiesVersion,'(attenuation and absorption in dB/cm, brain absorption as fraction)')
    print(BENCH.TissueProperties)

    BENCH.RunCombinationBenchMark1(PPW=6)
    BENCH.RunCombinationBenchMark1(PPW=9)
    BENCH.RunCombinationBenchMark2(PPW=6)
    BENCH.RunCombinationBenchMark2(PPW=9)
    BENCH.GenerateReportsBenchmark(benchtype=1,PPW=6)
    BENCH.GenerateReportsBenchmark(benchtype=1,PPW=9)
    BENCH.GenerateReportsBenchmark(benchtype=2,PPW=6)
    BENCH.GenerateReportsBenchmark(benchtype=2,PPW=9)

if __name__ == "__main__":
    main()
