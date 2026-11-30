'''
Execute BabelBrain Benchmark tests
Author: Samuel Pichardo, Ph.D. University of Calgary
Date: Nov 30, 2026

Prepare a YAML file with the  inputs fields as below

BasesDir: '/Users/spichardo/Library/CloudStorage/OneDrive-UniversityofCalgary/GDrive/Ac Properties KBP/Benchmarks'
XlsInput: '/Users/spichardo/Library/CloudStorage/OneDrive-UniversityofCalgary/GDrive/Ac Properties KBP/Benchmarks/TablePropertiesSimulationsV5.xlsx'
TempDataOutDir: '/Users/spichardo/Library/CloudStorage/OneDrive-UniversityofCalgary/GDrive/Ac Properties KBP/Benchmarks/OutputDir'
InFix: 'Oct28_2026'
ComputingDevice: 'M3'
COMPUTING_BACKEND: 3  #1 for CUDA, 2 for OpenCL, 3 for Metal
Frequency: 500.0e3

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
        
