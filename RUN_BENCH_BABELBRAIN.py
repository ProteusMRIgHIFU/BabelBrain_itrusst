'''
Execute BabelBrain Benchmark tests
Author: Samuel Pichardo, Ph.D. University of Calgary
Date: Nov 30, 2026

Runs the full tissue-property sensitivity analysis (see Code.BENCHMARKS):
Benchmark 1 (water + brain slab) and Benchmark 2 (water + skull shell + brain),
each at 6 and 9 points per wavelength, followed by the reports (figures plus
xlsx/csv tables) for each of the four combinations. Cases already computed are
skipped, so an interrupted run can be resumed by running the same command again.

Prepare a YAML file with the input fields below (see ExampleInput.yaml):

BasesDir: '/path/to/Benchmarks'             # results, reports and BENCH_INPUT.h5
XlsInput: '/path/to/TablePropertiesSimulationsV5.xlsx'  # tissue property table
TempDataOutDir: '/path/to/Benchmarks/OutputDir'  # BabelBrain scratch files
InFix: 'Oct28_2026'                         # label for result folders/reports
ComputingDevice: 'M3'                       # GPU name (substring match)
COMPUTING_BACKEND: 3  #1 for CUDA, 2 for OpenCL, 3 for Metal, 4 for MLX
Frequency: 500.0e3                          # Hz

Then run script with

  python RUN_BENCH_BABELBRAIN.py InputParams.yaml
'''
import yaml
import numpy as np
import pandas as pd
import Code
from pprint import pprint
import argparse

def main():
    '''
    Command-line entry point: read the input YAML and run all benchmarks and reports.

    Prints the parsed property table (attenuation and absorption converted from
    dB/cm to Np/m) for reference only. The table actually used by the simulations
    is read again, and converted, inside each ``Code.BENCHMARKS`` method.
    '''

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('InputYAML')
    a = ap.parse_args()
    print(a)

    with open(a.InputYAML) as f:
        Inputs=yaml.safe_load(f)

    print('Inputs:')
    pprint(Inputs)

    BENCH=Code.BENCHMARKS(BasesDir=Inputs['BasesDir'],
                        XlsInput=Inputs['XlsInput'],
                        TempDataOutDir=Inputs['TempDataOutDir'],
                        InFix=Inputs['InFix'],
                        ComputingDevice=Inputs['ComputingDevice'],
                        COMPUTING_BACKEND=Inputs['COMPUTING_BACKEND'],
                        Frequency=Inputs['Frequency'])

    df=pd.read_excel(Inputs['XlsInput']).ffill(axis=0)
    mux = pd.MultiIndex.from_frame(df[['TissueType','Property','Classifier']])

    df=pd.DataFrame(df['Value'].values,index=mux,columns=['Value']).sort_index()
    for k in df.index.unique('TissueType'):
            df.loc[(k,'Attenuation'),'Value']=df.loc[k,'Attenuation']['Value'].values*100/(20*np.log10(np.exp(1)))
            df.loc[(k,'Absorption'),'Value']=df.loc[k,'Absorption']['Value'].values*100/(20*np.log10(np.exp(1)))

    print(df)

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
        
