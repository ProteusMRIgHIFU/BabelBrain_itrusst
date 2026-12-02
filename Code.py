'''
Sensitivity analysis of BabelBrain acoustic and thermal outputs to tissue properties.

The benchmark drives BabelBrain's own Step 2 (acoustic, ``CalculateFieldProcess``) and
Step 3 (thermal, ``CalculateThermalProcess``) workers, without the GUI. It uses
BabelBrain's "benchmark test file" mode: instead of a segmented skull from
CT/ZTE/PETRA, an HDF5 file (``BENCH_INPUT.h5``) provides a synthetic material map
plus a list of materials with their acoustic and thermal properties. When BabelBrain
gets ``BenchmarkTestFile``:

* Step 2 (``TranscranialModeling/.../babel_integration_base.py``) replaces its
  material list with ``Materials``, replaces the FDTD material map with
  ``MaterialMap`` (the shapes must match exactly), uses ``QCorrArr`` = 1, computes the
  spatial step from the smallest speed of sound in ``Materials``, and fixes the
  Rayleigh source radius to 35 mm.
* Step 3 (``ThermalModeling/CalculateTemperatureEffects.py``) takes ``SpecificHeat``,
  ``Conductivity``, ``Perfusion`` and ``Absorption`` from ``Materials``. It treats
  the last material as "brain" and uses ``TestType`` to choose what counts as
  "skull" and which monitoring points to record.

Step 1 (domain generation) is not run. ``RunMaskGeneration`` writes a placeholder
``*_BabelViscoInput.nii.gz`` that is just good enough for Step 2 to place the
transducer and build a domain, whose material map is then overwritten by the
benchmark map.

Workflow per tested property value (see ``BENCHMARKS``):
    ``BenchmarkDomain`` -> ``BENCH_INPUT.h5`` -> ``ALL_SIM`` (placeholder mask ->
    acoustic -> thermal) -> thermal ``.h5`` moved to
    ``<BasesDir>/Benchmark<N>_<InFix>_v<version>_<PPW>PPW/``
then ``BENCHMARKS.GenerateReportsBenchmark`` builds the tornado-style plots and tables.
'''
import numpy as np
import pandas as pd
import sys
import os
import time
from multiprocessing import Process, Queue
import nibabel
from glob import glob
import matplotlib
import matplotlib.pyplot as plt
import shutil

# ## Additions to path
# BabelBrain (pinned to v0.8.9) is a git submodule in ./BabelBrain. The repository root
# (BabelBrain.*, TranscranialModeling, ThermalModeling) and the inner BabelBrain/
# folder (Utils, GPUFunctions, ...) must be go first on sys.path.
BABELBRAIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'BabelBrain')
if not os.path.isfile(os.path.join(BABELBRAIN_DIR, 'BabelBrain', 'CalculateMaskProcess.py')):
    raise ImportError(f'BabelBrain code not found in {BABELBRAIN_DIR}.\n'
                      'Clone this repository with "git clone --recursive", or run\n'
                      '"git submodule update --init --recursive" inside it.')
for _p in (os.path.join(BABELBRAIN_DIR, 'BabelBrain'), BABELBRAIN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from BabelBrain.CalculateMaskProcess import CalculateMaskProcess
from TranscranialModeling.babel_integration.babel_integration_helpers import GetSmallestSOS
#we use the Single Element sim setting
from BabelBrain.CalculateFieldProcess import CalculateFieldProcess 
from BabelBrain.Babel_Thermal.CalculateThermalProcess import CalculateThermalProcess
from ThermalModeling.CalculateTemperatureEffects import GetThermalOutName

from BabelViscoFDTD.H5pySimple import ReadFromH5py,SaveToH5py
from skimage.measure import label, regionprops, regionprops_table

# ## Function to generate input files from trajectories
# It calls the same code as in the BabelBrain's GUI step 1

#: FDTD domain size (voxels, excluding PML) that BabelBrain produces for this
#: transducer/target setup at each PPW. The benchmark material maps must have this
#: exact shape (plus PML), because BabelBrain asserts that its own map and the
#: benchmark map match.
_DomainSizes ={6:(141,141,253),9:(213, 213, 381)}

def RunMaskGeneration(BasePath,
                      ID,
                      Frequency=500e3,
                      BasePPW=6,
                      DepthFromSkin=30.0, #in mm
                      TxSystem='Single',
                      AllMaterial=[]):
    '''
    Write a placeholder Step 1 output (``*_BabelViscoInput.nii.gz``) for a benchmark run.

    Takes the place of BabelBrain's Step 1 (``CalculateMaskProcess``). Step 2 only
    needs this mask to find the skin entry and the target and to size the domain.
    The real tissue layout comes later from the benchmark file. The mask is a block
    of label 1 (soft tissue) twice the size of ``_DomainSizes[BasePPW]``, with one
    voxel of label 5 (BabelBrain's target label) on the central axis at
    ``DepthFromSkin`` below the top face. The z axis is flipped to match
    BabelBrain's convention.

    The voxel size uses the same rule as BabelBrain: smallest speed of sound /
    ``Frequency`` / ``BasePPW``. If ``AllMaterial`` is given, the smallest
    longitudinal or (non-zero) shear speed of sound in it is used, which mirrors
    ``CreateSimConditions`` in benchmark mode. Otherwise BabelBrain's
    ``GetSmallestSOS`` default is used.

    Parameters
    ----------
    BasePath : str
        Output folder (the same folder used later as the "subject" folder in Step 2).
    ID : str
        Subject/run identifier used as the file name prefix.
    Frequency : float
        Ultrasound frequency in Hz.
    BasePPW : int
        Points per wavelength (6 or 9; a key of ``_DomainSizes``).
    DepthFromSkin : float
        Target depth below the top of the mask, in mm.
    TxSystem : str
        BabelBrain transducer name, only used in the file name.
    AllMaterial : list of dict
        The benchmark ``Materials`` list (needs ``LongSoS`` and ``ShearSoS`` in m/s).

    Output
    ------
    ``<BasePath>/<ID>_<TxSystem>_<f>kHz_<PPW>PPW_BabelViscoInput.nii.gz``
    '''


    sz=np.array(_DomainSizes[BasePPW])*2 #we just double the size as initial empty mask
    if len(AllMaterial)==0:
        SmallestSoS= GetSmallestSOS(Frequency,bShear=True)
    else:
        SmallestSoS=1e6
        for e in AllMaterial:
            SmallestSoS=np.min((SmallestSoS,e['LongSoS']))
            if e['ShearSoS']!=0:
                SmallestSoS=np.min((SmallestSoS,e['ShearSoS']))

    prefix = ID + '_' + TxSystem +'_%ikHz_%iPPW_BabelViscoInput.nii.gz' %(int(Frequency/1e3),BasePPW)
    InputSim=os.path.join(BasePath,prefix)

    SpatialStep=np.round(SmallestSoS/Frequency/BasePPW*1e3,3) #step of mask to reconstruct , mm
    print("Frequency, SmallestSoS, BasePPW, SpatialStep",Frequency, SmallestSoS, BasePPW,SpatialStep)

    affine=np.eye(4)
    affine[:3,:3]*=SpatialStep
    MaterialMap=np.ones(sz,np.uint32)
    center=sz//2
    center[2]=int(DepthFromSkin/SpatialStep)
    MaterialMap[center[0],center[1],center[2]]=5 #target
    MaterialMap=np.flip(MaterialMap,axis=2)
    maskNifti=nibabel.Nifti1Image(MaterialMap,affine)
    maskNifti.to_filename(InputSim)



# ## Function to run transcranial ultrasound modelling

def DistanceOutPlaneToFocus(FocalLength,Diameter):
    '''
    Distance on the axis from a spherical cap's exit plane (its rim) to its focus.

    For a spherically focused transducer with radius of curvature ``FocalLength``
    and aperture ``Diameter``, this is sqrt(F**2 - (D/2)**2). Units are the same as
    the inputs (meters in this module). For the 64 mm / 64 mm transducer used in the
    benchmarks this is about 55.4 mm.
    '''
    return np.sqrt(FocalLength**2-(Diameter/2)**2)

def RunAcousticSimSingle(T1W,
                  ID,
                  TxSystem='Single',
                  deviceName='M1',
                  Aperture = 50e-3, #in m
                  FocalLength = 50e-3, #in m
                  Frequency=500e3, #in Hz
                  PPW=6,
                  COMPUTING_BACKEND=3,
                  zLengthBeyonFocalPointWhenNarrow=40e-3, #distance to run simulation beyond target
                  TxAdjustmentZ = 0.0, 
                  bUseCT = False,
                  bForceHomogenousMedium=False,
                  BenchmarkTestFile=''):
    '''
    Run BabelBrain Step 2 (water-only and "transcranial" FDTD fields) for a single-element transducer.

    Does what the GUI's Step 2 does for the "Single" transducer
    (``geometry_type='simple_focused'``) by calling ``CalculateFieldProcess`` in a
    child process and relaying its log messages to stdout. The function:

    1. Reads the Step 1 mask written by ``RunMaskGeneration`` and finds the target
       (label 5) and the skin entry on the same line of sight.
    2. Sets ``TxMechanicalAdjustmentZ`` so the geometric focus lands on the target:
       (distance from exit plane to focus) - (skin-to-target distance) +
       ``TxAdjustmentZ``. X/Y adjustments are zero.
    3. Starts ``CalculateFieldProcess(queue, [ID_TxSystem], TxSystem, **kargs)``.

    When ``BenchmarkTestFile`` is set, BabelBrain swaps in the benchmark materials and
    material map (see the module docstring). The output is
    ``<ID>_Single_<f>kHz_<PPW>PPW_Foc<F>_Diam<D>_DataForSim.h5`` in the same folder
    as ``T1W``.

    Parameters
    ----------
    T1W : str
        Path to a T1W image. Only its folder is used: that folder is where outputs
        go, and its name becomes BabelBrain's subject ``ID``. The file does not need
        to exist.
    ID : str
        Prefix of the Step 1 mask (``RunMaskGeneration``) and of the output files.
    TxSystem : str
        BabelBrain transducer name. Only ``'Single'`` is supported here (the mask
        file name is hardcoded with ``_Single_``).
    deviceName : str
        GPU device name, matched as a substring by BabelViscoFDTD (e.g. ``'M3'``).
    Aperture, FocalLength : float
        Transducer diameter and radius of curvature, in m.
    Frequency : float
        Frequency in Hz.
    PPW : int
        Points per wavelength.
    COMPUTING_BACKEND : int
        1 CUDA, 2 OpenCL, 3 Metal, 4 MLX.
    zLengthBeyonFocalPointWhenNarrow : float
        How far (m) the domain extends past the focus. This sets the domain length
        and has to agree with ``_DomainSizes``.
    TxAdjustmentZ : float
        Extra axial offset (m) added to the computed mechanical adjustment.
    bUseCT : bool
        Passed through to BabelBrain; always False for benchmarks.
    bForceHomogenousMedium : bool
        BabelBrain test mode that fills the domain with one material (not used with
        a benchmark file).
    BenchmarkTestFile : str
        Path to the ``BENCH_INPUT.h5`` written by ``BenchmarkDomain.SaveBenchmark``.

    Raises
    ------
    RuntimeError
        If the worker reports ``--Babel-Brain-Low-Error``.
    '''

    basedir,pID=os.path.split(os.path.split(T1W)[0])
    
    Target=[ID+'_'+TxSystem]

    InputSim=os.path.join(os.path.split(T1W)[0],ID+'_Single_%ikHz_%iPPW_BabelViscoInput.nii.gz' %(int(Frequency/1e3),PPW))
    print('InputSim',InputSim, basedir,pID)

    MaskData = nibabel.load(InputSim)
    FinalMask=np.flip(MaskData.get_fdata(),axis=2)

    VoxelSize=MaskData.header.get_zooms()[0]/1e3
    TargetLocation =np.array(np.where(FinalMask==5.0)).flatten()
    LineOfSight=FinalMask[TargetLocation[0],TargetLocation[1],:]
    StartSkin=np.where(LineOfSight>0)[0].min()
    DistanceFromSkin = (TargetLocation[2]-StartSkin)*VoxelSize
    

    Diameter = Aperture
    DOut=DistanceOutPlaneToFocus(FocalLength,Diameter)
    ZMax=DOut-DistanceFromSkin
    ZMaxSkin = np.round(ZMax*1e3,1)/1e3
    print('ZMaxSkin',ZMaxSkin,'DistanceFromSkin',DistanceFromSkin,'DOut',DOut)


    #no relocation of Tx
    TxMechanicalAdjustmentX= 0.0 #in m
    TxMechanicalAdjustmentY= 0.0 #in m
    TxMechanicalAdjustmentZ= ZMaxSkin+TxAdjustmentZ  #in m
    print('DistanceFromSkin',DistanceFromSkin,'ZMaxSkin',ZMaxSkin,'TxMechanicalAdjustmentZ',TxMechanicalAdjustmentZ)
    ZIntoSkin =0.0
    CurDistance=ZMaxSkin-TxMechanicalAdjustmentZ
    if CurDistance < 0:
        ZIntoSkin = np.abs(CurDistance)

    extrasuffix='Foc%03.1f_Diam%03.1f_' %(FocalLength*1e3,Aperture*1e3)
   
    Frequencies = [Frequency]
    basePPW=[PPW]
    T0=time.time()
    kargs={}
    kargs['extrasuffix']=extrasuffix
    kargs['ID']=pID
    kargs['deviceName']=deviceName
    kargs['is_custom_tx']=False
    kargs['geometry_type']='simple_focused' # see BabelBrain/SelFiles/transducer_list.yaml
    kargs['COMPUTING_BACKEND']=COMPUTING_BACKEND
    kargs['basePPW']=basePPW
    kargs['basedir']=basedir+os.sep
    kargs['Aperture']=Aperture
    kargs['FocalLength']=FocalLength
    kargs['TxMechanicalAdjustmentZ']=TxMechanicalAdjustmentZ
    kargs['TxMechanicalAdjustmentX']=TxMechanicalAdjustmentX
    kargs['TxMechanicalAdjustmentY']=TxMechanicalAdjustmentY
    kargs['ZIntoSkin']=ZIntoSkin
    kargs['Frequencies']=Frequencies
    kargs['zLengthBeyonFocalPointWhenNarrow']=zLengthBeyonFocalPointWhenNarrow
    kargs['bUseCT']=bUseCT
    kargs['bPETRA'] = False
    kargs['bMinimalSaving']=False
    kargs['bUseRayleighForWater']= False 
    kargs['bForceHomogenousMedium']=bForceHomogenousMedium
    kargs['BenchmarkTestFile']=BenchmarkTestFile

    # Start mask generation as separate process.
    bNoError=True
    queue=Queue()
    T0=time.time()
    fieldWorkerProcess = Process(target=CalculateFieldProcess, 
                                args=(queue,Target,TxSystem),
                                kwargs=kargs)
    fieldWorkerProcess.start()      
    # progress.
    while fieldWorkerProcess.is_alive():
        time.sleep(0.1)
        while queue.empty() == False:
            cMsg=queue.get()
            print(cMsg,end='')
            if '--Babel-Brain-Low-Error' in cMsg:
                bNoError=False  
    fieldWorkerProcess.join()
    while queue.empty() == False:
        cMsg=queue.get()
        print(cMsg,end='')
        if '--Babel-Brain-Low-Error' in cMsg:
            bNoError=False
    if bNoError:
        TEnd=time.time()
        print('Total time',TEnd-T0)
        print("*"*40)
        print("*"*5+" DONE ultrasound simulation.")
        print("*"*40)
    else:
        print("*"*40)
        print("*"*5+" Error in execution.")
        print("*"*40)
        raise RuntimeError("Error when running transcranial simulation!!")


def RunThermalSim(case,
                  AllDC_PRF_Duration,
                  TxSystem='Single',
                  deviceName='M1',
                  Frequency=500e3,
                  COMPUTING_BACKEND=3,
                  BaseIsppa=5.0,
                  bForceNoAbsorptionSkullScalp=True,
                  bRefocus = False,
                  BenchmarkTestFile=''):
    '''
    Run BabelBrain Step 3 (BHTE thermal simulation) on a Step 2 result.

    Does what the GUI's Step 3 does by calling ``CalculateThermalProcess`` in a child
    process. Every timing regime in ``AllDC_PRF_Duration`` is simulated at
    ``BaseIsppa``. Because the bioheat equation is linear in the heat source, results
    can later be rescaled to any other intensity (``BENCHMARKS.AnalysisBenchMark``
    does this).

    When ``BenchmarkTestFile`` is set, thermal properties (``SpecificHeat``,
    ``Conductivity``, ``Perfusion``, ``Absorption`` as a fraction of attenuation) come
    from the benchmark ``Materials``. "Brain" is the last material, and the skull
    selection and monitoring points depend on ``TestType``:
    1 -> one point (max in brain); 2 -> brain max and skull (material 1) max.

    Parameters
    ----------
    case : str
        Path to the Step 2 ``*_DataForSim.h5`` file.
    AllDC_PRF_Duration : list of dict
        Sonication regimes. Each entry needs ``DC`` (duty cycle 0-1), ``PRF`` (Hz),
        ``Duration`` and ``DurationOff`` (s), ``Repetitions``,
        ``NumberGroupedSonications`` and ``PauseBetweenGroupedSonications`` (s), e.g.
        ``{'DC':0.1,'PRF':5.0,'Duration':80.0,'DurationOff':80.0,'Repetitions':1,
        'NumberGroupedSonications':1,'PauseBetweenGroupedSonications':0.0}``.
    TxSystem : str
        BabelBrain transducer name. It decides which pressure map is used
        (``p_amp`` or ``p_amp_refocus``).
    deviceName : str
        GPU device name (substring match).
    Frequency : float
        Frequency in Hz.
    COMPUTING_BACKEND : int
        1 CUDA, 2 OpenCL, 3 Metal, 4 MLX.
    BaseIsppa : float
        Isppa (W/cm^2) used for the simulation. In BabelBrain this is the water-only
        (free field) intensity at the focus.
    bForceNoAbsorptionSkullScalp : bool
        In normal (segmented) mode, sets absorption in scalp and skull to zero. It has
        no effect in benchmark mode, where absorption comes from the benchmark file.
    bRefocus : bool
        Use the refocused field (phased arrays only).
    BenchmarkTestFile : str
        Path to ``BENCH_INPUT.h5``.

    Output
    ------
    One ``.h5`` per regime, named by BabelBrain's ``GetThermalOutName``, next to ``case``.

    Raises
    ------
    RuntimeError
        If the worker reports ``--Babel-Brain-Low-Error``.
    '''

    kargs={}
    kargs['deviceName']=deviceName
    kargs['COMPUTING_BACKEND']=COMPUTING_BACKEND
    kargs['Isppa']=BaseIsppa

    kargs['TxSystem']=TxSystem
    if kargs['TxSystem'] in ['CTX_500','Single','H246','BSonix']:
        kargs['sel_p']='p_amp'
    else:
        if bRefocus:
            kargs['sel_p']='p_amp_refocus'
        else:
            kargs['sel_p']='p_amp'

    kargs['Frequency']=Frequency
    kargs['BaselineTemperature']=37.0
    kargs['LimitBHTEIterationsPerProcess']=100
    kargs['bForceNoAbsorptionSkullScalp']=bForceNoAbsorptionSkullScalp
    kargs['BenchmarkTestFile']=BenchmarkTestFile
    kargs['bMergedSimulation']=False
    kargs['MergedPressureRatio']=[]
    kargs['bConcatenateSimulations']=False

    ExtraData={}
    # Start mask generation as separate process.
    queue=Queue()
    fieldWorkerProcess = Process(target=CalculateThermalProcess, 
                                args=(queue,case,AllDC_PRF_Duration,ExtraData),
                                kwargs=kargs)
    fieldWorkerProcess.start()  

    # Start mask generation as separate process.
    T0=time.time()
    bNoError=True
    
    
    # progress.
    while fieldWorkerProcess.is_alive():
        time.sleep(0.1)
        while queue.empty() == False:
            cMsg=queue.get()
            print(cMsg,end='')
            if '--Babel-Brain-Low-Error' in cMsg:
                bNoError=False  
    fieldWorkerProcess.join()
    while queue.empty() == False:
        cMsg=queue.get()
        print(cMsg,end='')
        if '--Babel-Brain-Low-Error' in cMsg:
            bNoError=False
    if bNoError:
        TEnd=time.time()
        print('Total time',TEnd-T0)
        print("*"*40)
        print("*"*5+" DONE thermal simulation.")
        print("*"*40)
    else:
        print("*"*40)
        print("*"*5+" Error in execution.")
        print("*"*40)
        raise RuntimeError("Error when running thermal simulation!!")

def CalcVolumetricMetrics(Data,voxelsize):
    '''
    Size and position of the -6 dB (half-max) focal volume of a 3D map.

    Normalizes ``Data`` to its maximum and thresholds it at 0.5. If there are
    several connected regions, the largest is kept. The region is then described by
    its centroid, volume and the axes of its equivalent ellipsoid (from
    second-order central moments; see ``ellipsoid_axis_lengths``).

    Note: half of the maximum is -6 dB for a pressure map, but -3 dB for an intensity
    map.

    Parameters
    ----------
    Data : ndarray (3D)
        Field to analyze (e.g. ``p_map``).
    voxelsize : array-like of 3 floats
        Voxel size per axis. Outputs use the same unit.

    Returns
    -------
    dict
        ``centroid`` (3,), ``volume``, ``long_axis``, ``minor_axis_1``, ``minor_axis_2``.
        Each axis is scaled by the voxel size of the array axis at the same index,
        which is exact only for isotropic voxels.
    '''
    DataN=Data/Data.max()
    label_img=label(DataN>=0.5)
    props = regionprops(label_img)#, properties=('centroid',   'area', 'moments_central','axis_major_length','axis_minor_length'))
    Res={}
    if len(props)>1:
        # print('more than one region')
        Volumes=[]
        for p in props:
            Volumes.append(p['area'])  
        # print(Volumes)
        p=props[np.argmax(Volumes)]
    else:
        p=props[0]
    Res['centroid']=p['centroid']*voxelsize
    Res['volume']=p['area']*np.prod(voxelsize)
    Axes=ellipsoid_axis_lengths(p['moments_central'])
    Res['long_axis']=Axes[0]*voxelsize[0]
    Res['minor_axis_1']=Axes[1]*voxelsize[1]
    Res['minor_axis_2']=Axes[2]*voxelsize[2]
    # print(Res)
    return Res

def ellipsoid_axis_lengths(central_moments):
    """Compute ellipsoid major, intermediate and minor axis length.

    Adapted from scikit-image's ``regionprops`` (``axis_major_length`` for 3D):
    full axis lengths of the solid ellipsoid with the same second moments as the
    region, in voxel units.

    Parameters
    ----------
    central_moments : ndarray
        Array of central moments as given by ``moments_central`` with order 2.

    Returns
    -------
    axis_lengths: tuple of float
        The ellipsoid axis lengths in descending order.
    """
    m0 = central_moments[0, 0, 0]
    sxx = central_moments[2, 0, 0] / m0
    syy = central_moments[0, 2, 0] / m0
    szz = central_moments[0, 0, 2] / m0
    sxy = central_moments[1, 1, 0] / m0
    sxz = central_moments[1, 0, 1] / m0
    syz = central_moments[0, 1, 1] / m0
    S = np.asarray([[sxx, sxy, sxz], [sxy, syy, syz], [sxz, syz, szz]])
    # determine eigenvalues in descending order
    eigvals = np.sort(np.linalg.eigvalsh(S))[::-1]
    return tuple([np.sqrt(20.0 * e) for e in eigvals])    


class ALL_SIM(object):
    '''
    One run of the BabelBrain pipeline (placeholder Step 1 -> Step 2 -> Step 3) on a benchmark domain.

    Holds the settings that the three module-level runners share and works out the
    BabelBrain output file names. All intermediate files go to ``BasePath``. Each
    benchmark case reuses the same ``ID`` and folder, so each run overwrites the
    previous one. ``BENCHMARKS`` moves the thermal result out after each run.

    Parameters
    ----------
    ID : str
        Run identifier, used as the file name prefix.
    BasePath : str
        Working folder for BabelBrain inputs and outputs.
    T1W : str
        Placeholder T1W path inside ``BasePath``. Only its folder is used
        (see ``RunAcousticSimSingle``).
    ComputingDevice : str
        GPU device name (substring match, e.g. ``'M3'``).
    COMPUTING_BACKEND : int
        1 CUDA, 2 OpenCL, 3 Metal, 4 MLX.
    Frequency : float
        Frequency in Hz.
    PPW : int
        Points per wavelength (a key of ``_DomainSizes``).
    TX : dict
        Transducer settings passed as keyword arguments to ``RunAcousticSimSingle``:
        ``TxSystem`` (``'Single'``), ``Aperture`` and ``FocalLength`` (m).
    zLengthBeyonFocalPointWhenNarrow : float
        How far (m) the domain extends past the focus.
    BaseIsppa : float
        Isppa (W/cm^2) for the thermal simulation.
    AllDC_PRF_Duration : list of dict
        Sonication regimes (see ``RunThermalSim``).
    BenchmarkTestFile : str
        Path to ``BENCH_INPUT.h5``.
    DepthFromSkin : float
        Target depth (mm) in the placeholder mask.

    Attributes
    ----------
    CSVFile : str
        CSV name BabelBrain would use for the first regime (currently not used).
    '''
    def __init__(self,
                 ID,
                 BasePath,
                 T1W,
                 ComputingDevice,
                 COMPUTING_BACKEND,
                 Frequency,
                 PPW,
                 TX,
                 zLengthBeyonFocalPointWhenNarrow,
                 BaseIsppa,
                 AllDC_PRF_Duration,
                 BenchmarkTestFile,
                 DepthFromSkin=30.0, #in mm
                ):
        self.BasePath=BasePath
        self.T1W=T1W
        self.ComputingDevice=ComputingDevice
        self.COMPUTING_BACKEND=COMPUTING_BACKEND
        self.Frequency=Frequency
        self.BasePPW=PPW
        self.TX=TX
        self.zLengthBeyonFocalPointWhenNarrow=zLengthBeyonFocalPointWhenNarrow
        self.BaseIsppa=BaseIsppa
        self.AllDC_PRF_Duration=AllDC_PRF_Duration
        self.BenchmarkTestFile=BenchmarkTestFile
        self.ID=ID
        self.DepthFromSkin=DepthFromSkin
        
        if self.TX['TxSystem']=='Single':
            case = os.path.join(self.BasePath,ID+'_Single_%ikHz_%iPPW_Foc%03.1f_Diam%03.1f_DataForSim.h5' \
                                       %(int(self.Frequency/1e3),
                                         self.BasePPW,
                                         self.TX['FocalLength']*1e3,
                                         self.TX['Aperture']*1e3))
        else:
            case = os.path.join(self.BasePath,ID+'_'+self.TX['TxSystem'] + '_%ikHz_%iPPW_DataForSim.h5' \
                                       %(int(self.Frequency/1e3),self.BasePPW))
        combination=self.AllDC_PRF_Duration[0]
        ThermalName=GetThermalOutName(case,combination['Duration'],
                                                        combination['DurationOff'],
                                                        combination['DC'],
                                                        self.BaseIsppa,
                                                        combination['PRF'],
                                                        combination['Repetitions'])+'.h5'
        
        bdir,fn=os.path.split(ThermalName)
        newfn='_'.join(fn.split('_')[1:]).replace('.h5','.csv')
        
        newfn=os.path.join(bdir,newfn)
        self.CSVFile=newfn

    def RUN_ALL_DOMAIN_GENERATION(self,bForceRecalc=False):
        '''
        Step 1 replacement: write the placeholder mask with ``RunMaskGeneration``.

        The voxel size is based on the materials in ``BenchmarkTestFile``, so it
        matches the spatial step BabelBrain will compute in Step 2.
        ``bForceRecalc`` is accepted for symmetry with the other steps, but the mask
        is always regenerated.
        '''
        ID=self.ID
        InputBData=ReadFromH5py(self.BenchmarkTestFile)
        RunMaskGeneration(self.BasePath,
                      ID,
                      Frequency=self.Frequency,
                      BasePPW=self.BasePPW,
                      DepthFromSkin=self.DepthFromSkin,
                      TxSystem=self.TX['TxSystem'],
                      AllMaterial=InputBData['Materials'])

    def RUN_ALL_TUS(self,bForceHomogenousMedium=False,
                    bForceRecalc=False):
        '''
        Step 2: run the acoustic simulation with ``RunAcousticSimSingle``.

        Skips the run if the ``*_DataForSim.h5`` output already exists, unless
        ``bForceRecalc`` is True. The benchmarks always pass True, because each case
        reuses the same file name. Afterwards, the large ``*_FullElastic*.nii.gz``
        and ``.stl`` byproducts are deleted from ``BasePath``.
        '''

        if self.TX['TxSystem']=='Single':
            fn = os.path.join(self.BasePath,self.ID+'_Single_%ikHz_%iPPW_Foc%03.1f_Diam%03.1f_DataForSim.h5' \
                                        %(int(self.Frequency/1e3),
                                            self.BasePPW,
                                            self.TX['FocalLength']*1e3,
                                            self.TX['Aperture']*1e3))
        else:
            fn = os.path.join(self.BasePath,self.ID+'_'+self.TX['TxSystem'] + '_%ikHz_%iPPW_DataForSim.h5' \
                                        %(int(self.Frequency/1e3),self.BasePPW))
        if os.path.isfile(fn) and not bForceRecalc:
            print('skipping ', self.ID,'already calculated')
            return
        
        RunAcousticSimSingle(self.T1W,
                        self.ID,
                        deviceName=self.ComputingDevice,
                        Frequency=self.Frequency, #in Hz
                        PPW=self.BasePPW,
                        COMPUTING_BACKEND=self.COMPUTING_BACKEND,
                        zLengthBeyonFocalPointWhenNarrow=self.zLengthBeyonFocalPointWhenNarrow, 
                        bUseCT = False,
                        bForceHomogenousMedium=bForceHomogenousMedium,
                        BenchmarkTestFile=self.BenchmarkTestFile,
                        **self.TX)
        st=glob(self.BasePath+'/*_FullElastic*.nii.gz')
        st+=glob(self.BasePath+'/*.stl')
        for s in st:
            os.remove(s)

    def RUN_ALL_THERMAL(self,bForceNoAbsorptionSkullScalp=True):
        '''
        Step 3: run the thermal simulation with ``RunThermalSim`` for every regime.

        The thermal simulation always runs, even if outputs exist (they are
        overwritten). Intermediate ``.mat`` and ``*AllCombinations*.h5`` files are
        then deleted.

        Returns
        -------
        dict
            ``{ID: [thermal .h5 path per regime, in the order of AllDC_PRF_Duration]}``.
        '''
        ALL_RESULTFiles={}
        
        if self.TX['TxSystem']=='Single':
            case = os.path.join(self.BasePath,self.ID+'_Single_%ikHz_%iPPW_Foc%03.1f_Diam%03.1f_DataForSim.h5' \
                                        %(int(self.Frequency/1e3),
                                            self.BasePPW,
                                            self.TX['FocalLength']*1e3,
                                            self.TX['Aperture']*1e3))
        else:
            case = os.path.join(self.BasePath,self.ID+'_'+self.TX['TxSystem'] + '_%ikHz_%iPPW_DataForSim.h5' \
                                        %(int(self.Frequency/1e3),self.BasePPW))
        PrevFiles=[]
        resfiles=[]
        for combination in self.AllDC_PRF_Duration:
            ThermalName=GetThermalOutName(case,combination['Duration'],
                                                    combination['DurationOff'],
                                                    combination['DC'],
                                                    self.BaseIsppa,
                                                    combination['PRF'],
                                                    combination['Repetitions'])+'.h5'

            resfiles.append(ThermalName)
    
            if os.path.isfile(ThermalName):
                PrevFiles.append(ThermalName)
    
        RunThermalSim(case,
                        self.AllDC_PRF_Duration,
                        TxSystem=self.TX['TxSystem'],
                        Frequency=self.Frequency,
                        deviceName=self.ComputingDevice,
                        COMPUTING_BACKEND=self.COMPUTING_BACKEND,
                        BaseIsppa=self.BaseIsppa,
                        bRefocus = False,
                        bForceNoAbsorptionSkullScalp=bForceNoAbsorptionSkullScalp,
                        BenchmarkTestFile=self.BenchmarkTestFile)
        st=glob(self.BasePath+'/*.mat')+glob(self.BasePath+'/*AllCombinations*.h5')
        for s in st:
            os.remove(s)
        ALL_RESULTFiles[self.ID]=resfiles
        return ALL_RESULTFiles

class BenchmarkDomain(object):
    '''
    Synthetic material map and material list for BabelBrain's benchmark-file mode.

    The grid is sized to match exactly the domain BabelBrain builds for the
    benchmark transducer at a given PPW (``_DomainSizes`` plus PML on each side),
    because BabelBrain asserts that the shapes match before swapping in the map.
    ``MaterialMap`` values index into ``Materials``.

    Parameters
    ----------
    PPW : int
        Points per wavelength (6 or 9).
    PMLSize : int
        PML thickness in voxels. It must match BabelBrain's PML (12).
    SoS : float
        Speed of sound (m/s) used for the spatial step: ``SoS/Frequency/PPW``.
        Use the smallest speed of sound among the materials so it agrees with
        BabelBrain.
    Frequency : float
        Frequency in Hz.

    Attributes
    ----------
    MaterialMap : ndarray (uint32)
        Material index per voxel (all water/0 until a ``CreateBenchmark*`` call).
    xc, yc, zc : ndarray
        Voxel coordinates (m). x/y are centered, and z = 0 at the inner edge of the
        top PML.
    SpatialStep : float
        Voxel size (m).
    Materials : list of dict
        Set by ``CreateBenchmark*``.
    TestType : int
        Set by ``CreateBenchmark*``. It is read by BabelBrain's thermal step to pick
        the brain/skull regions and monitoring points.
    '''
    def __init__(self,PPW=6,
                 PMLSize=12,
                 SoS=1480.0,
                 Frequency=5e5):
        self.PPW=PPW
        sz=_DomainSizes[PPW]
        self.N1=sz[0]+PMLSize*2
        self.N2=sz[1]+PMLSize*2
        self.N3=sz[2]+PMLSize*2
        self.SpatialStep = SoS/Frequency/PPW
        print('SpatialStep',self.SpatialStep)
        self.MaterialMap=np.zeros([self.N1,self.N2,self.N3],dtype=np.uint32)
        self.PMLSize=PMLSize
        self.xc=np.arange(self.N1)*self.SpatialStep
        self.yc=np.arange(self.N2)*self.SpatialStep
        self.zc=np.arange(self.N3)*self.SpatialStep
        self.zc-=self.SpatialStep*self.PMLSize
        self.xc-=np.mean(self.xc)
        self.yc-=np.mean(self.yc)

    def CreateBenchmark1(self,BenchMarkMaterialWater={'Density':994.0, #kg/m3 
                                        'LongSoS':1500.0, #m/s
                                        'LongAtt':0.0,
                                        'ShearSoS':0.0, #m/s
                                        'ShearAtt':0.0}, #Np/m
                                   BenchMarkMaterial1={'Density':1000.0, #kg/m3 
                                        'LongSoS':1500.0, #m/s
                                        'LongAtt':5.0,
                                        'ShearSoS':0.0, #m/s
                                        'ShearAtt':0.0}): #Np/m
            '''
            Benchmark 1: a water layer over a semi-infinite soft-tissue (brain) slab.

            Material 0 (water) fills the PML plus about 21.5 mm (30 - 8.5 mm)
            below the top of the domain. Material 1 (brain) fills the rest. This
            tests sensitivity to soft-tissue properties alone, with no skull.
            ``TestType`` = 1, so BabelBrain's thermal step monitors the maximum
            temperature in the brain (the last material).

            Each material dict needs the acoustic keys ``Density`` (kg/m^3),
            ``LongSoS``, ``ShearSoS`` (m/s), ``LongAtt``, ``ShearAtt`` (Np/m) and the
            thermal keys ``SpecificHeat`` (J/kg/K), ``Conductivity`` (W/m/K),
            ``Perfusion`` (mL/min/kg) and ``Absorption`` (fraction of ``LongAtt``
            turned into heat). The defaults only include the acoustic keys, so in
            practice you always pass full dicts (``BENCHMARKS`` does).
            '''
            self.MaterialMap[:,:,:]=1
            #we place a water layer in the top spaced out from the source outplane of 21.4 mm. 
            #Source must have a focal length of 64 mm and a radius of 32 mm
            nStepsWater=int(np.round((30e-3 -8.5e-3)/self.SpatialStep))
            self.MaterialMap[:,:,:self.PMLSize+1+nStepsWater]=0
    
            self.Materials=[]
            print('BenchMarkMaterialWater',BenchMarkMaterialWater)
            self.Materials.append(BenchMarkMaterialWater)
            self.Materials.append(BenchMarkMaterial1) #Np/m
            self.TestType=1
        
    def CreateBenchmark2(self,BenchMarkMaterialWater={'Density':994.0, #kg/m3 
                                    'LongSoS':1500.0, #m/s
                                    'LongAtt':0.0,
                                    'ShearSoS':0.0, #m/s
                                    'ShearAtt':0.0}, #Np/m
                              BenchMarkMaterial1={'Density':1000.0, #kg/m3 
                                    'LongSoS':1500.0, #m/s
                                    'LongAtt':5.0,
                                    'ShearSoS':0.0, #m/s
                                    'ShearAtt':0.0},
                              BenchMarkMaterial2={'Density':1600.0, #kg/m3 
                                    'LongSoS':2100.0, #m/s
                                    'LongAtt':20.0,
                                    'ShearSoS':0.0, #m/s
                                    'ShearAtt':0.0},
                              radius1Sphere=75e-3,
                              radius2Sphere=68.5e-3,
                              DistanceOutPlane=27.5e-3):
        '''
        Benchmark 2: a spherical skull shell over brain, in water.

        Two concentric spheres sit on the beam axis. Their shared center is placed
        so the outer surface touches z = ``DistanceOutPlane`` (measured from the
        first plane of the domain, PML included).

        * Material 0: water (outside ``radius1Sphere``).
        * Material 1: skull (``BenchMarkMaterial2``), the shell between
          ``radius2Sphere`` and ``radius1Sphere``. It is 6.5 mm thick with the
          defaults.
        * Material 2: brain (``BenchMarkMaterial1``), inside ``radius2Sphere``.

        The brain is the last material, as BabelBrain's thermal step expects.
        ``TestType`` = 2: the thermal step treats material 1 as skull and records
        the maximum temperature in both brain and skull. Material dicts use the same
        keys as in ``CreateBenchmark1``.
        '''

        SpatialStep=self.SpatialStep
        xc=np.arange(self.N1)*SpatialStep
        yc=np.arange(self.N2)*SpatialStep
        zc=np.arange(self.N3)*SpatialStep
        xc-=np.mean(xc)
        yc-=np.mean(yc)
        zc=zc-DistanceOutPlane
        xx,yy,zz=np.meshgrid(xc,yc,zc,indexing='ij')
        zOrigin=radius1Sphere
        sphere1=(xx**2+yy**2+(zz-zOrigin)**2)<=radius1Sphere**2
        sphere2=(xx**2+yy**2+(zz-zOrigin)**2)<=radius2Sphere**2-SpatialStep**2
        self.MaterialMap[sphere1]=1
        self.MaterialMap[sphere2]=2

        self.Materials=[]
        self.Materials.append(BenchMarkMaterialWater)
        self.Materials.append(BenchMarkMaterial2)
        self.Materials.append(BenchMarkMaterial1)
        self.TestType=2


    def PlotBenhmark(self,savefig=''):
        '''
        Show the central x-z slice of ``MaterialMap`` (for checking the geometry).

        Depth is shown in mm with the same 8.5 mm offset used in
        ``CreateBenchmark1``, and is limited to 8.5-120 mm. If ``savefig`` is not
        empty, the figure is also saved to that path.
        '''
        ex=[self.xc.min()*1e3,
            self.xc.max()*1e3,
            self.zc.max()*1e3+8.5,
            self.zc.min()*1e3+8.5]

        plt.figure()
        sz=self.MaterialMap.shape
        plt.imshow(self.MaterialMap[sz[0]//2,:,:].T,extent=ex)
        plt.ylim(120.0,8.5)
        plt.xlabel('X (mm)')
        plt.ylabel('Z (mm)')
        if len(savefig)>0:
            plt.savefig(savefig,dpi=200,bbox_inches='tight')

    def SaveBenchmark(self,fname):
        '''
        Write the benchmark input file that BabelBrain reads as ``BenchmarkTestFile``.

        The HDF5 file (written with BabelViscoFDTD's ``SaveToH5py``) has the keys
        ``MaterialMap``, ``SpatialStep``, ``Materials`` and ``TestType``. BabelBrain
        also reads the optional keys ``QCorrArr`` and ``FixedAcousticPower``, which
        are not written here.
        '''
        BData={'MaterialMap':self.MaterialMap,
               'SpatialStep':self.SpatialStep,
               'Materials':self.Materials,
               'TestType':self.TestType}
        SaveToH5py(BData,fname)

#: Tissue property bounds from the ITRUSST properties repository. Each release is
#: tagged (v0.2.2, ...), and bounds.csv in a tag only holds that release's values.
ITRUSST_BOUNDS_URL = ('https://raw.githubusercontent.com/ITRUSST/itrusst_properties/'
                      'v{version}/literature_web/data/bounds.csv')

#: Translation from the ITRUSST CSV vocabulary to the names used by the
#: benchmark code (the same as the original spreadsheet).
_CSV_TISSUES = {'water':'Water', 'brain':'Brain', 'skull':'Skull'}
_CSV_PROPERTIES = {'density':'Density',
                   'sound_speed':'SoS',
                   'attenuation':'Attenuation',
                   'absorption':'Absorption',
                   'specific_heat':'Specific Heat',
                   'thermal_conductivity':'Thermal Conductivity',
                   'perfusion':'Perfusion'}
_CSV_BOUNDS = {'reference':'Reference', 'uniform':'Reference', 'low':'LOW', 'high':'HIGH'}

#: Units the benchmark code expects, per property (with per-tissue exceptions).
#: Any other unit in the CSV is an error, because the value would be used with
#: the wrong scale.
_CSV_UNITS = {'density':'kg/m3',
              'sound_speed':'m/s',
              'attenuation':'dB/cm @0.5 MHz',
              'absorption':'dB/cm @0.5 MHz',
              'specific_heat':'J/kg/K',
              'thermal_conductivity':'W/m/K',
              'perfusion':'mL/min/kg'}
_CSV_UNITS_EXCEPTIONS = {('brain','absorption'):'fraction'}


def LoadTissueProperties(Version, Source=None, SaveCopyTo=None):
    '''
    Load one version of the ITRUSST tissue property bounds as the benchmark table.

    By default the file is downloaded from the GitHub tag ``v<Version>`` of
    https://github.com/ITRUSST/itrusst_properties
    (``literature_web/data/bounds.csv``), so a given version always gives the
    same values. The CSV vocabulary is translated to the names used by the rest
    of this module (see ``_CSV_TISSUES``, ``_CSV_PROPERTIES``, ``_CSV_BOUNDS``),
    with water's ``uniform`` values treated as ``Reference``. Values are returned
    in the CSV units: attenuation and skull/water absorption in dB/cm, brain
    absorption as a fraction of attenuation. The dB/cm to Np/m conversion happens
    in the ``BENCHMARKS`` methods.

    Parameters
    ----------
    Version : str
        Property release to use, e.g. ``'0.2.2'``. Versions before 0.2.2 use an
        older CSV format (no units, brain absorption in dB/cm) and are rejected.
    Source : str, optional
        Local path or URL of a ``bounds.csv`` to use instead of the GitHub tag
        (e.g. for offline runs). It must contain ``Version``.
    SaveCopyTo : str, optional
        If given, the CSV rows used are saved to this path, as a record of the
        exact inputs of a run.

    Returns
    -------
    pandas.DataFrame
        One ``Value`` column indexed by (``TissueType``, ``Property``,
        ``Classifier``), sorted.

    Raises
    ------
    ValueError
        If the file does not contain ``Version``, has unexpected tissues,
        properties, bounds or units, or is missing a value.
    '''
    Version=str(Version).lstrip('v')
    if Source is None:
        Source=ITRUSST_BOUNDS_URL.format(version=Version)
    print('Loading tissue properties version',Version,'from',Source)
    try:
        raw=pd.read_csv(Source,dtype={'version':str})
    except Exception as e:
        raise ValueError(f'Could not read tissue properties from {Source}. '
                         f'Check that version {Version} exists '
                         '(see https://github.com/ITRUSST/itrusst_properties/tags).') from e

    for c in ['version','tissue','property','bound','value','unit']:
        if c not in raw.columns:
            raise ValueError(f'Column "{c}" not found in {Source}. '
                             'Only tissue property versions 0.2.2 or newer are supported.')

    sel=raw[raw['version']==Version].copy()
    if len(sel)==0:
        raise ValueError(f'Version {Version} not found in {Source} '
                         f'(it has: {", ".join(sorted(raw["version"].unique()))})')

    for col,vocab in [('tissue',_CSV_TISSUES),('property',_CSV_PROPERTIES),('bound',_CSV_BOUNDS)]:
        unknown=set(sel[col])-set(vocab)
        if unknown:
            raise ValueError(f'Unexpected {col} values in {Source}: {sorted(unknown)}')

    for _,r in sel.iterrows():
        expected=_CSV_UNITS_EXCEPTIONS.get((r['tissue'],r['property']),_CSV_UNITS[r['property']])
        if r['unit']!=expected:
            raise ValueError(f'Unit of {r["tissue"]} {r["property"]} is "{r["unit"]}", expected "{expected}"')

    df=pd.DataFrame({'TissueType':sel['tissue'].map(_CSV_TISSUES),
                     'Property':sel['property'].map(_CSV_PROPERTIES),
                     'Classifier':sel['bound'].map(_CSV_BOUNDS),
                     'Value':sel['value'].astype(float)})
    df=df.set_index(['TissueType','Property','Classifier']).sort_index()

    if df.index.duplicated().any():
        raise ValueError(f'Duplicated entries in {Source}: {list(df.index[df.index.duplicated()])}')
    for t in _CSV_TISSUES.values():
        bounds=['Reference'] if t=='Water' else ['Reference','LOW','HIGH']
        for p in _CSV_PROPERTIES.values():
            for b in bounds:
                if (t,p,b) not in df.index:
                    raise ValueError(f'Missing value for {t} {p} {b} in {Source}')

    if SaveCopyTo is not None:
        sel.to_csv(SaveCopyTo,index=False)
    return df


class BENCHMARKS(object):
    '''
    One-at-a-time sensitivity analysis of BabelBrain outputs to tissue properties.

    Loads one version of the ITRUSST tissue property bounds
    (``LoadTissueProperties``) and, for each property and each classifier
    (``Reference``/``LOW``/``HIGH``), builds a benchmark domain where only that one
    value differs from the reference. It then runs BabelBrain Steps 2 and 3 on it
    and stores one thermal ``.h5`` per case. Finished cases are skipped, so an
    interrupted run can be resumed. Result folders and reports include the
    property version, so results from different versions never mix.

    Property table: ``TissueType`` (``Water``/``Brain``/``Skull``), ``Property``
    (``Density``, ``SoS``, ``Attenuation``, ``Absorption``, ``Specific Heat``,
    ``Thermal Conductivity``, ``Perfusion``), ``Classifier`` and ``Value``.
    Attenuation is given in dB/cm and converted to Np/m. Absorption is a fraction
    for brain and dB/cm for skull; skull absorption is converted to a fraction of
    skull attenuation, since BabelBrain expects a fraction. A copy of the CSV rows
    used is saved as ``<BasesDir>/TissueProperties_v<version>.csv``.

    Every case uses a 64 mm aperture, 64 mm focal length single-element transducer,
    an Isppa of 5 W/cm^2, and one 80 s on / 80 s off sonication at 10% duty cycle
    and 5 Hz PRF.

    Parameters
    ----------
    PropertiesVersion : str
        ITRUSST tissue property version to run, e.g. ``'0.2.2'``.
    BasesDir : str
        Root folder for ``BENCH_INPUT.h5``, the per-benchmark result folders
        (``Benchmark<N>_<InFix>_v<version>_<PPW>PPW``) and the reports.
    PropertiesSource : str, optional
        Local path or URL of a ``bounds.csv`` to use instead of the GitHub tag of
        ``PropertiesVersion`` (e.g. for offline runs).
    TempDataOutDir : str
        Working folder for BabelBrain's intermediate files.
    InFix : str
        Label added to result folders and report names.
    ComputingDevice : str
        GPU device name (substring match, e.g. ``'M3'``).
    COMPUTING_BACKEND : int
        1 CUDA, 2 OpenCL, 3 Metal, 4 MLX.
    Frequency : float
        Frequency in Hz. ``AnalysisBenchMark`` assumes 500 kHz.
    '''
    def __init__(self,
                 PropertiesVersion,
                 BasesDir,
                 TempDataOutDir,
                 InFix,
                 PropertiesSource=None,
                 ComputingDevice='M3',
                 COMPUTING_BACKEND=3 , #1 for CUDA, 2 for OpenCL, 3 for Metal, 4 for MLX
                 Frequency=500e3,
                 ):
        self.BasesDir=BasesDir
        self.PropertiesVersion=str(PropertiesVersion).lstrip('v')
        os.makedirs(BasesDir,exist_ok=True)
        # loaded once here, so a wrong version or a bad file fails before any simulation
        self.TissueProperties=LoadTissueProperties(self.PropertiesVersion,
                                                   Source=PropertiesSource,
                                                   SaveCopyTo=os.path.join(BasesDir,
                                                        f'TissueProperties_v{self.PropertiesVersion}.csv'))
        self.TempDataOutDir=TempDataOutDir
        self.InFix=InFix
        self.ComputingDevice=ComputingDevice
        self.COMPUTING_BACKEND=COMPUTING_BACKEND
        self.Frequency=Frequency

    def ResultsDir(self,benchtype,PPW):
        '''Folder with the thermal results of one benchmark type and PPW.'''
        return os.path.join(self.BasesDir,
                            f'Benchmark{benchtype}_{self.InFix}_v{self.PropertiesVersion}_{PPW}PPW')

    def RunCombinationBenchMark1(self,PPW=6):
        '''
        Run Benchmark 1 (water + brain slab) for every brain property value.

        Builds one ``CreateBenchmark1`` domain per (Property, Classifier). Water
        and brain start at their ``Reference`` values and only the tested brain
        property is changed. The reference case runs once. Results go to
        ``<BasesDir>/Benchmark1_<InFix>_v<version>_<PPW>PPW/Bench1_<Property>_<Classifier>.h5``
        (``Bench1_Reference.h5`` for the baseline). Cases whose file already exists
        are skipped.

        Parameters
        ----------
        PPW : int
            Points per wavelength (6 or 9).
        '''
        BasePath = self.TempDataOutDir
        ID ='Test'
    
        ComputingDevice=self.ComputingDevice
        COMPUTING_BACKEND=self.COMPUTING_BACKEND
        BenchmarkTestFile=os.path.join(self.BasesDir,'BENCH_INPUT.h5')

        df=self.TissueProperties.copy()

        #we convert attenuation from dB to Neper
        for k in df.index.unique('TissueType'):
            df.loc[(k,'Attenuation'),'Value']=df.loc[k,'Attenuation']['Value'].values*100/(20*np.log10(np.exp(1)))
            if k=='Skull':
                df.loc[(k,'Absorption'),'Value']=df.loc[k,'Absorption']['Value'].values*100/(20*np.log10(np.exp(1)))

        os.makedirs(BasePath,exist_ok=True)
        
        bBaseLineDone=False
        BabelNames={'Density':'Density',
                    'SoS':'LongSoS',
                    'Absorption':'Absorption',
                    'Attenuation':'LongAtt',
                    'Perfusion':'Perfusion',
                    'Specific Heat':'SpecificHeat',
                    'Thermal Conductivity':'Conductivity'}

        
        for Property in df.index.unique('Property'):
            for case in df.index.unique('Classifier'):
                if case == 'Reference':
                    fname = 'Bench1_Reference'
                else:
                    fname = f'Bench1_{Property}_'
                if case =='Reference' and bBaseLineDone:
                    continue
                if case !='Reference':
                    fname += case
                fname+='.h5'
                #we populate first with the Baseline values, and we also populate water values
                BenchMarkMaterialWater={}
                BenchMarkMaterial1={}
                for k in BabelNames:
                    BenchMarkMaterial1[BabelNames[k]]=df.loc['Brain', k,'Reference']['Value']
                    BenchMarkMaterialWater[BabelNames[k]]=df.loc['Water', k,'Reference']['Value']

                #we also add a few extra not used for this test with 0 values
                BenchMarkMaterial1['ShearSoS']=0.0
                BenchMarkMaterial1['ShearAtt']=0.0
                BenchMarkMaterialWater['ShearSoS']=0.0
                BenchMarkMaterialWater['ShearAtt']=0.0

                BenchMarkMaterial1[BabelNames[Property]]=df.loc['Brain', Property,case]['Value']
                

                print(Property,case,fname,BenchMarkMaterial1)
                
                if case =='Reference' and not bBaseLineDone:
                    bBaseLineDone=True

                FinalOutDir=self.ResultsDir(1,PPW)
                os.makedirs(FinalOutDir,exist_ok=True)

                fullname = os.path.join(FinalOutDir,fname)


                if os.path.isfile(fullname):
                    print('skipping', fullname)
                    continue
        
                T1W = os.path.join(BasePath,'T1.nii.gz') # this file does not really exist, but this is how the rest of code 
                Frequency=self.Frequency
                TX={}
                TX['TxSystem']='Single'
                TX['Aperture'] = 64e-3
                TX['FocalLength'] = 64e-3
                zLengthBeyonFocalPointWhenNarrow = 0.09562858
                
                BaseIsppa = 5.0
                AllDC_PRF_Duration=[]
                entry={'DC':0.1,
                    'PRF':5.0,'Duration':80.0,'DurationOff':80.0,
                    'Repetitions':1,
                    'NumberGroupedSonications':1,
                    'PauseBetweenGroupedSonications':0.0}

                AllDC_PRF_Duration.append(entry)
            
                C=BenchmarkDomain(PPW=PPW)
                C.CreateBenchmark1(BenchMarkMaterialWater=BenchMarkMaterialWater,
                                BenchMarkMaterial1=BenchMarkMaterial1)

                C.SaveBenchmark(BenchmarkTestFile)
        
                S=ALL_SIM(ID,
                                BasePath,
                                T1W,
                                ComputingDevice,
                                COMPUTING_BACKEND,
                                Frequency,
                                PPW,
                                TX,
                                zLengthBeyonFocalPointWhenNarrow,
                                BaseIsppa,
                                AllDC_PRF_Duration,
                                BenchmarkTestFile)
                S.RUN_ALL_DOMAIN_GENERATION()
                S.RUN_ALL_TUS(bForceRecalc=True)
                resfiles=S.RUN_ALL_THERMAL(bForceNoAbsorptionSkullScalp=False)
                shutil.move(resfiles['Test'][0],fullname)

    #we run for sensitivity analysis for soft tissue
    def RunCombinationBenchMark2(self,PPW=6):
        '''
        Run Benchmark 2 (water + skull shell + brain) for every brain and skull property value.

        Builds one ``CreateBenchmark2`` domain per (TissueType in Brain/Skull,
        Property, Classifier). All tissues start at their ``Reference`` values and
        one property of one tissue is changed. Skull absorption is always passed to
        BabelBrain as a fraction of skull attenuation, so changing skull attenuation
        also recalculates that fraction to keep the absorption coefficient (Np/m)
        constant. A ``ValueError`` is raised if the fraction is above 1. Results go
        to ``<BasesDir>/Benchmark2_<InFix>_v<version>_<PPW>PPW/Bench2_<Tissue>_<Property>_<Classifier>.h5``
        (``Bench2_Reference.h5`` for the baseline). Cases whose file already exists
        are skipped.

        Parameters
        ----------
        PPW : int
            Points per wavelength (6 or 9).
        '''
        BasePath = self.TempDataOutDir
        ID ='Test'
    
        ComputingDevice=self.ComputingDevice
        COMPUTING_BACKEND=self.COMPUTING_BACKEND
        BenchmarkTestFile=os.path.join(self.BasesDir,'BENCH_INPUT.h5')

        df=self.TissueProperties.copy()

        #we convert attenuation and absorption from dB to Neper
        for k in df.index.unique('TissueType'):
            df.loc[(k,'Attenuation'),'Value']=df.loc[k,'Attenuation']['Value'].values*100/(20*np.log10(np.exp(1)))
            if k=='Skull':
                df.loc[(k,'Absorption'),'Value']=df.loc[k,'Absorption']['Value'].values*100/(20*np.log10(np.exp(1)))

        os.makedirs(BasePath,exist_ok=True)
        
        bBaseLineDone=False
        BabelNames={'Density':'Density',
                    'SoS':'LongSoS',
                    'Absorption':'Absorption',
                    'Attenuation':'LongAtt',
                    'Perfusion':'Perfusion',
                    'Specific Heat':'SpecificHeat',
                    'Thermal Conductivity':'Conductivity'}

        for TissueType in ['Brain','Skull']:
            for Property in df.index.unique('Property'):
                for case in df.index.unique('Classifier'):
                    if case == 'Reference':
                        fname = 'Bench2_Reference'
                    else:
                        fname = f'Bench2_{TissueType}_{Property}_'
                    if case =='Reference' and bBaseLineDone:
                        continue
                    if case !='Reference':
                        fname += case
                    fname+='.h5'

                    #we populate first with the Reference values, and we also populate water values
                    MATERIALS={}
                    MATERIALS['Water']={}
                    MATERIALS['Brain']={}
                    MATERIALS['Skull']={}

                    #For absorption, for the time being, we calculate the fraction now of the absorption over attenuation. 
                    #In future version of BabelBrain, we will code in Np/m, but because the tested values are never 
                    # above the attenuation, we can stil use a fraction. We are adding a sanity test that it can 
                    # never be above 1.0

                    for k in BabelNames:
                        for kk in MATERIALS:
                            if kk=='Skull':
                                #for skull we need special handling for absorption
                                if k!='Absorption':
                                    MATERIALS[kk][BabelNames[k]]=df.loc[kk, k,'Reference']['Value']
                                else:
                                    Absorption = df.loc[kk, 'Absorption','Reference']['Value'] / df.loc[kk, 'Attenuation','Reference']['Value']
                                    if Absorption>1.0:
                                        raise ValueError(f'Absorption can never be larger than 1.0. Error for Reference value for {kk}')
                                    MATERIALS[kk][BabelNames['Absorption']]=Absorption
                                    print('Absorption reference',kk,Absorption,df.loc[kk, 'Attenuation','Reference'])
                            else:
                                MATERIALS[kk][BabelNames[k]]=df.loc[kk, k,'Reference']['Value']
        
                    #we also add a few extra not used for this test with 0 values
                    for k in MATERIALS:
                        MATERIALS[k]['ShearSoS']=0.0
                        MATERIALS[k]['ShearAtt']=0.0

                    #we just modify one single value
                    if TissueType=='Skull':
                        #for skull we need special handling for absorption
                        if Property != 'Absorption':
                            MATERIALS[TissueType][BabelNames[Property]]=df.loc[TissueType, Property,case]['Value']
                            if Property == 'Attenuation': #we need to change absorption to make it relative to attenuation
                                Absorption=df.loc[TissueType, 'Absorption','Reference']['Value']/df.loc[TissueType, Property,case]['Value']
                                if Absorption>1.0:
                                    raise ValueError(f'Absorption can never be larger than 1.0. Error for test for {TissueType} {Property} and {case}, ')
                                MATERIALS[TissueType][BabelNames['Absorption']]=Absorption                        
                        else: 
                            Absorption=df.loc[TissueType, Property,case]['Value']/df.loc[TissueType, 'Attenuation','Reference']['Value']
                            if Absorption>1.0:
                                raise ValueError(f'Absorption can never be larger than 1.0. Error for test for {TissueType} {Property} and {case}')
                            MATERIALS[TissueType][BabelNames[Property]]=Absorption
                    else:
                        MATERIALS[TissueType][BabelNames[Property]]=df.loc[TissueType, Property,case]['Value']
                    
                    
                    if case =='Reference' and not bBaseLineDone:
                        bBaseLineDone=True

                    FinalOutDir=self.ResultsDir(2,PPW)
                    os.makedirs(FinalOutDir,exist_ok=True)

                    fullname = os.path.join(FinalOutDir,fname)

                    if os.path.isfile(fullname):
                        print('skipping', fullname)
                        continue
                    
                    T1W = os.path.join(BasePath,'T1.nii.gz')
                    Frequency=500e3
                    TX={}
                    TX['TxSystem']='Single'
                    TX['Aperture'] = 64e-3
                    TX['FocalLength'] = 64e-3
                    zLengthBeyonFocalPointWhenNarrow = 0.09562858
                    
                    BaseIsppa = 5.0
                    AllDC_PRF_Duration=[]
                    entry={'DC':0.1,
                        'PRF':5.0,'Duration':80.0,'DurationOff':80.0,
                        'Repetitions':1,
                        'NumberGroupedSonications':1,
                        'PauseBetweenGroupedSonications':0.0}
        
                    AllDC_PRF_Duration.append(entry)
                    
                    
                    C=BenchmarkDomain(PPW=PPW)
                    C.CreateBenchmark2(BenchMarkMaterialWater=MATERIALS['Water'],
                                    BenchMarkMaterial1=MATERIALS['Brain'],
                                    BenchMarkMaterial2=MATERIALS['Skull'])
                    C.SaveBenchmark(BenchmarkTestFile)
        
                    S=ALL_SIM(ID,
                                    BasePath,
                                    T1W,
                                    ComputingDevice,
                                    COMPUTING_BACKEND,
                                    Frequency,
                                    PPW,
                                    TX,
                                    zLengthBeyonFocalPointWhenNarrow,
                                    BaseIsppa,
                                    AllDC_PRF_Duration,
                                    BenchmarkTestFile)
                    S.RUN_ALL_DOMAIN_GENERATION()
                    S.RUN_ALL_TUS(bForceRecalc=True)
                    resfiles=S.RUN_ALL_THERMAL(bForceNoAbsorptionSkullScalp=False)
                    shutil.move(resfiles['Test'][0],fullname)

                
    def AnalysisBenchMark(self,AdjustedIsspa=60,benchtype=2,PPW=6):
        '''
        Extract safety and efficacy metrics from every thermal result of a benchmark.

        Each case is rescaled to the same free-field (water) intensity
        ``AdjustedIsspa``, as an operator would program it. The in-tissue Isppa is
        ``AdjustedIsspa * RatioLosses``, where ``RatioLosses`` is BabelBrain's
        tissue/water energy ratio. Temperature rises scale linearly with the ratio
        to the simulated ``Isppa``. Thermal dose (CEM43, in minutes) is recalculated
        from the rescaled temperature curves at the monitoring points with R = 0.25
        below 43 °C and 0.5 at or above.

        Metrics per case:

        * ``Max. Intensity Brain``: in-tissue Isppa (W/cm^2) at the pressure peak in
          brain.
        * ``Max. Temperature Brain`` / ``Skull``: peak temperature rise (°C) from
          BabelBrain's ``TI`` / ``TIC``. Skull is NaN for Benchmark 1.
        * ``Max. Temperature Target``: temperature rise at the end of sonication at
          the pressure peak in brain.
        * ``MI``: mechanical index from the peak pressure (assumes 0.5 MHz).
        * ``Thermal Dose Brain`` / ``Skull``: CEM43 at the monitoring points.

        Parameters
        ----------
        AdjustedIsspa : float
            Free-field Isppa (W/cm^2) to normalize to.
        benchtype : int
            1 or 2.
        PPW : int
            Selects the results folder.

        Returns
        -------
        FinalData : dict of lists
            One row per case (``Type`` = case label, e.g. ``'Brain SoS HIGH'``),
            including ``Reference``.
        OrgData : dict
            Per metric, ``{'Property': [...], 'High': [...], 'Low': [...]}`` for the
            non-reference cases, ready for low/high range plots. Property labels are
            LaTeX symbols with a tissue subscript (e.g. ``$c_b$``).
        '''


        shortnames={}
        shortnames['SoS']='$c'
        shortnames['Density']='$\\rho'
        shortnames['Attenuation']='$\\alpha' 	
        shortnames['Thermal Conductivity']='$\\kappa'
        shortnames['Specific Heat']='$C'
        shortnames['Perfusion']='$\\omega'
        shortnames['Absorption']='$\\beta'

        def RCoeff(Temperature):
            R = np.ones(Temperature.shape)*0.25
            R[Temperature>=43]=0.5
            return R
        df=self.TissueProperties.copy()

        #we convert attenuation and absorption from dB to Neper
        for k in df.index.unique('TissueType'):
            df.loc[(k,'Attenuation'),'Value']=df.loc[k,'Attenuation']['Value'].values*100/(20*np.log10(np.exp(1)))
            if k=='Skull':
                df.loc[(k,'Absorption'),'Value']=df.loc[k,'Absorption']['Value'].values*100/(20*np.log10(np.exp(1)))
        
        bBaseLineDone=False

        FinalData={'Type':[],
                'Max. Intensity Brain':[],
                # 'Intensity Target':[],
                'Max. Temperature Brain':[],
                'Max. Temperature Skull':[],
                'Max. Temperature Target':[],
                'MI':[],
                'Thermal Dose Brain':[],
                'Thermal Dose Skull':[]}
                #   'Thermal Dose Target':[]}

        def mb():
            return {'Property':[],
                    'High':[],
                    'Low':[]}
        OrgData={'Max. Intensity Brain':mb(),
                # 'Intensity Target':mb(),
                'Max. Temperature Brain':mb(),
                'Max. Temperature Skull':mb(),
                'Max. Temperature Target':mb(),
                'MI':mb(),
                'Thermal Dose Brain':mb(),
                'Thermal Dose Skull':mb()}
                #   'Thermal Dose Target':mb()}

        FocusZLoc=np.sqrt(64**2-32**2)
        
        
        # for prop in df.index.unique('Property'):
        if benchtype==1:
            types=['Brain']
        else:
            types=['Brain','Skull']
        for TissueType in types:
            for prop in shortnames:
                for case in df.index.unique('Classifier'):
                    if case =='Reference':
                        fname = f'Bench{benchtype}_Reference'
                    else:
                        if benchtype==1:
                            fname = f'Bench{benchtype}_{prop}_'
                        else:
                            fname = f'Bench{benchtype}_{TissueType}_{prop}_'
                    if case =='Reference' and bBaseLineDone:
                        continue
                    if case !='Reference':
                        fname += case
                    stype=fname.split(f'Bench{benchtype}_')[1].replace('_',' ')
                    fname+='.h5'
                    # print(fname)
                    if case =='Reference' and not bBaseLineDone:
                        bBaseLineDone=True

                    fullname=os.path.join(self.ResultsDir(benchtype,PPW),fname)
                    DataThermal=ReadFromH5py(fullname)
        
                    zv=DataThermal['z_vec'].copy()
                    zv-=zv.min()
                    ZFocInd=np.argmin(np.abs(zv-FocusZLoc))
                    focxy=DataThermal['p_map'].shape[0]//2
                    # print('ZFocInd',ZFocInd)
                    
                    SelIsppa=AdjustedIsspa*DataThermal['RatioLosses']
                    IsppaRatio=SelIsppa/DataThermal['Isppa']
                    BaselineTemperature=DataThermal['BaselineTemperature']
                    AdjustedTemp=((DataThermal['TemperaturePoints']-BaselineTemperature)*IsppaRatio+BaselineTemperature)
                    DoseUpdate=np.trapezoid(RCoeff(AdjustedTemp)**(43.0-AdjustedTemp),dx=DataThermal['dt'],axis=1)/60
        
                    MTB=DataThermal['TI']*IsppaRatio+BaselineTemperature
                    
                    #assert(np.isclose(MTB,AdjustedTemp[0].max()))
        
                    if benchtype==2:
                        MTCCEM=DoseUpdate[1]
                        SelBrain=np.isin(DataThermal['MaterialMap'],[2])
                        MTC=DataThermal['TIC']*IsppaRatio+BaselineTemperature
                    else:
                        MTC=np.nan
                        MTCCEM=np.nan
                        SelBrain=np.isin(DataThermal['MaterialMap'],[1])
                    MTBCEM=DoseUpdate[0]

                    Loc=DataThermal['TargetLocation'] #target location

                    #This is temperature at target or at the plane if multipoint
                
                    
                    DensityMap=DataThermal['MaterialList']['Density'][DataThermal['MaterialMap']]
                    SoSMap=    DataThermal['MaterialList']['SoS'][DataThermal['MaterialMap']]
                    ImpedanceMap=DensityMap*SoSMap
                    IntensityMap=DataThermal['p_map']**2/2/ImpedanceMap/1e4

        
                    IntensityMap*=IsppaRatio
                    
                    LocMax=np.array(np.where(DataThermal['p_map']==DataThermal['p_map'][SelBrain].max())).flatten()
                    ImpedanceLocMax= ImpedanceMap[LocMax[0],LocMax[1],LocMax[2]]
                    
                    assert(np.isclose(SelIsppa,IntensityMap[LocMax[0],LocMax[1],LocMax[2]]))

                    MTT=(DataThermal['TempEndFUS'][LocMax[0],LocMax[1],LocMax[2]]-BaselineTemperature)*IsppaRatio+BaselineTemperature
                    if benchtype==2:
                        MTTCEM=DoseUpdate[3] if len(DoseUpdate)==4 else DoseUpdate[1]
                    else:
                        MTTCEM=DoseUpdate[0]
                    
                    MI=np.sqrt(SelIsppa*1e4*ImpedanceLocMax*2)/1e6/np.sqrt(0.5)
                    FinalData['Type']+=[stype]
                    FinalData['Max. Intensity Brain']+=[SelIsppa]
                    FinalData['Max. Temperature Brain']+=[MTB-BaselineTemperature]
                    FinalData['Max. Temperature Skull']+=[MTC-BaselineTemperature]
                    FinalData['Max. Temperature Target']+=[MTT-BaselineTemperature]
                    FinalData['MI']+=[MI]
                    FinalData['Thermal Dose Brain']+=[MTBCEM]
                    FinalData['Thermal Dose Skull']+=[MTCCEM]
        
                    if case =='Reference':
                        continue
        
                    if ' HIGH' in stype:
                        for k in OrgData:
                            OrgData[k]['Property']+=[shortnames[prop]+f'_{TissueType.lower()[0]}$']
                        sk='High'
                    else:
                        sk='Low'
                    OrgData['Max. Intensity Brain'][sk]+=[SelIsppa]
                    OrgData['Max. Temperature Brain'][sk]+=[MTB-BaselineTemperature]
                    OrgData['Max. Temperature Skull'][sk]+=[MTC-BaselineTemperature]
                    OrgData['Max. Temperature Target'][sk]+=[MTT-BaselineTemperature]
                    OrgData['MI'][sk]+=[MI]
                    OrgData['Thermal Dose Brain'][sk]+=[MTBCEM]
                    OrgData['Thermal Dose Skull'][sk]+=[MTCCEM]

        return FinalData,OrgData

    def GenerateReportsBenchmark(self,PPW=6,benchtype=2):
        '''
        Plot and tabulate the sensitivity results of one benchmark.

        Calls ``AnalysisBenchMark`` and draws one panel per metric. Each tested
        property is a floating bar from its LOW to its HIGH result, and the
        reference value is a dotted line. Skull metrics are dropped for
        Benchmark 1. Saves ``BabelBrain_Benchmark<N>-<PPW>PPW-<InFix>-v<version>`` as
        ``.png``, ``.pdf``, ``.svg`` (figure) and ``.xlsx``, ``.csv`` (all cases)
        in ``BasesDir``. Switches matplotlib to the non-interactive ``Agg``
        backend, so it can run headless.
        '''
        matplotlib.use("Agg")
        
        infix=self.InFix

        Fb2,Ob2=self.AnalysisBenchMark(PPW=PPW,benchtype=benchtype)
        db=pd.DataFrame.from_dict(Fb2)
        if benchtype==1:
            db.drop(columns=['Max. Temperature Skull','Thermal Dose Skull'],inplace=True)
            Ob2.pop('Max. Temperature Skull')
            Ob2.pop('Thermal Dose Skull')
        # db=db.set_index('Type')
        base=db.loc[db['Type'] == 'Reference']

        plt.rcParams['font.size']=16
        if benchtype==2:
            fig,axs=plt.subplots(2,4,figsize=(30,13))
        else:
            fig,axs=plt.subplots(2,3,figsize=(30/4*3,13))
        axs=axs.flatten()
        for k,ax in zip(Ob2,axs):
            ds=pd.DataFrame.from_dict(Ob2[k])
            ds=ds.set_index('Property')
            bottoms = ds["Low"]
            heights = ds["High"] - ds["Low"]
            
            
            hbars=ax.bar(ds.index, heights, bottom=bottoms, color=np.array([162,33,21])/255, edgecolor="black")
            for lp in range(len(hbars.patches)//2):
                hbars.patches[lp].set_color([0.5,0.5,0.5])
            # ax.set_xticklabels(ax.get_xticklabels(), rotation=65, ha="right")
            plt.setp(ax.get_xticklabels(), rotation=65, ha="right")

            ax.plot(ax.get_xlim(),[base[k],base[k]],'b:',linewidth=3,label='Reference')
            if 'Intensity' in k:
                print(k,'ratio Reference/Low, Reference/High, \n',np.array(base[k])[0],ds["Low"],'\n',ds["High"])
            if 'Intensity' in k:
                ax.set_ylabel('W/cm$^2$',fontsize=20)
            elif 'Temperature' in k:
                ax.set_ylabel('$^{\\circ}$C',fontsize=20)
                if 'Brain' in k:
                    ax.set_ylim(0,1.4)
            elif 'Dose' in k:
                ax.set_ylabel('CEM43',fontsize=20)
            ax.set_ylim(0,ax.get_ylim()[1]*1.1)
            ax.tick_params(axis='x', labelsize=20)
            ax.set_title(k,fontsize=24)

        #last ax is hidden
        handles, labels = ax.get_legend_handles_labels()
        axs[-1].set_visible(False)
        fig.suptitle(f'Benchmark {benchtype} ',fontsize=18,y=0.99,weight='bold')
        plt.tight_layout()
        outfname= os.path.join(self.BasesDir,f'BabelBrain_Benchmark{benchtype}-{PPW}PPW-{infix}-v{self.PropertiesVersion}')
        fig.savefig(f'{outfname}.png',dpi=300,bbox_inches='tight')
        fig.savefig(f'{outfname}.pdf',bbox_inches='tight')
        fig.savefig(f'{outfname}.svg',bbox_inches='tight')
        db.set_index(['Type']).sort_index().to_excel(f'{outfname}.xlsx')
        db.set_index(['Type']).sort_index().to_csv(f'{outfname}.csv')
