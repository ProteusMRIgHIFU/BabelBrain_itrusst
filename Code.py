import numpy as np
import pandas as pd
import sys
import os
import time
from multiprocessing import Process, Queue
import nibabel
from glob import glob
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.axes_grid1 import ImageGrid
import shutil

# ## Additions to path
# We add the paths to BabelBrain

sys.path.append('/Users/spichardo/Documents/GitHub/BabelBrain')
sys.path.append('/Users/spichardo/Documents/GitHub/BabelBrain/BabelBrain')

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

_DomainSizes ={6:(141,141,253),9:(213, 213, 381)}

def RunMaskGeneration(BasePath,
                      ID,
                      Frequency=500e3,
                      BasePPW=6,
                      DepthFromSkin=30.0, #in mm
                      TxSystem='Single',
                      AllMaterial=[]):
    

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


# ## Function to run thermal modelling
# It calls the same code as in the BabelBrain's GUI step 3

# In[31]:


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
    Define AllDC_PRF_Duration as a list of dictionaries such as
    AllDC_PRF_Duration=[]
    entry={'DC':0.3,'PRF':10.0,'Duration':40.0,'DurationOff':40.0}
    AllDC_PRF_Duration.append(entry)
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
    def __init__(self,
                 ID,
                 BasePath,
                 T1W,
                 ComputingDevice,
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
                        COMPUTING_BACKEND=3,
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
                        COMPUTING_BACKEND=3,
                        BaseIsppa=self.BaseIsppa,
                        bRefocus = False,
                        bForceNoAbsorptionSkullScalp=bForceNoAbsorptionSkullScalp,
                        BenchmarkTestFile=self.BenchmarkTestFile)
        st=glob(self.BasePath+'/*.mat')+glob(self.BasePath+'/*AllCombinations*.h5')
        for s in st:
            os.remove(s)
        ALL_RESULTFiles[self.ID]=resfiles
        return ALL_RESULTFiles

    def DO_ANALYSIS(self,bKeepPlotsOpen=False,bMaskScalpSkull=True):
        DataCollection=[]
        
        for ID in self.MatResults:
            Data=[]
            if self.TX['TxSystem']=='Single':
                case = os.path.join(self.BasePath,ID+'_Single_%ikHz_%iPPW_Foc%03.1f_Diam%03.1f_DataForSim.h5' \
                                           %(int(self.Frequency/1e3),
                                             self.BasePPW,
                                             self.TX['FocalLength']*1e3,
                                             self.TX['Aperture']*1e3))
            else:
                case = os.path.join(self.BasePath,ID+'_'+self.TX['TxSystem'] + '_%ikHz_%iPPW_DataForSim.h5' \
                                           %(int(self.Frequency/1e3),self.BasePPW))
            PrevFiles=[]
            for combination in self.AllDC_PRF_Duration:
                ThermalName=GetThermalOutName(case,combination['Duration'],
                                                        combination['DurationOff'],
                                                        combination['DC'],
                                                        self.BaseIsppa,
                                                        combination['PRF'],
                                                        combination['Repetitions'])+'.h5'
                Data.append(ReadFromH5py(ThermalName))
            
            assert(len(Data)==2)

            line=[ID]
           
            A=Data[0]
            B=Data[1]
            maxTemp=0.0
            maxIntensity=0.0
            for a in [A,B]:
                Density=a['MaterialList']['Density'][a['MaterialMap']]
                SoS=a['MaterialList']['SoS'][a['MaterialMap']]
                a['Intensity']=a['p_map']**2/2/Density/SoS/1e4 # in W/cm2
                
                selReg=a['MaterialMap']<=3
                a['TempEndFUS']-=37.0
                if bMaskScalpSkull:
                    a['TempEndFUS'][selReg]=0.0
                if bMaskScalpSkull:
                    a['Intensity'][selReg]=0.0
                a['p_map'][selReg]=0.0
                a['IsppaWater']=a['Isppa']/a['RatioLosses']
                
                maxTemp=np.max((np.max(a['TempEndFUS']),maxTemp))
                maxIntensity=np.max((np.max(a['Intensity']),maxIntensity))
                a['z_vec']-=a['z_vec'][0]
                line.append(a['Intensity'].max())

            for a in [A,B]:
                a['TempEndFUS']/=maxTemp

            dx=np.mean(np.diff(a['x_vec']))
            zooms=np.array([dx,dx,dx])
            line.append(A['TempEndFUS'].max())
            line.append(B['TempEndFUS'].max())
            line.append(100 * np.abs(A['TempEndFUS'].max() - B['TempEndFUS'].max()))
            line.append(A['RatioLosses'])
            line.append(B['RatioLosses'])

            VolA=CalcVolumetricMetrics(A['p_map'],zooms)
            VolB=CalcVolumetricMetrics(B['p_map'],zooms)
            
            LocMaxA=np.where(A['p_map']==A['p_map'].max())
            LocMaxA=np.array([LocMaxA[0][0],LocMaxA[1][0],LocMaxA[2][0]])*zooms
           
            LocMaxB=np.where(B['p_map']==B['p_map'].max())
            LocMaxB=np.array([LocMaxB[0][0],LocMaxB[1][0],LocMaxB[2][0]])*zooms

            line.append(np.linalg.norm(VolA['centroid']-VolB['centroid']))
            line.append(np.linalg.norm(LocMaxA-LocMaxB))
            line.append(100 * (VolA['volume'] -VolB['volume']) /VolA['volume'])
            line.append( 100 * (VolA['long_axis'] - VolB['long_axis']) / VolA['long_axis'])
            line.append(100 * (VolA['minor_axis_1'] - VolB['minor_axis_1']) / VolA['minor_axis_1'])
            line.append(100 * (VolA['minor_axis_2'] - VolB['minor_axis_2']) / VolA['minor_axis_2'])

            #thermal profiles
            VolA=CalcVolumetricMetrics(A['TempEndFUS'],zooms)
            VolB=CalcVolumetricMetrics(B['TempEndFUS'],zooms)
            
            LocMaxA=np.where(A['TempEndFUS']==A['TempEndFUS'].max())
            LocMaxA=np.array([LocMaxA[0][0],LocMaxA[1][0],LocMaxA[2][0]])*zooms
           
            LocMaxB=np.where(B['TempEndFUS']==B['TempEndFUS'].max())
            LocMaxB=np.array([LocMaxB[0][0],LocMaxB[1][0],LocMaxB[2][0]])*zooms

            line.append(np.linalg.norm(VolA['centroid']-VolB['centroid']))
            line.append(np.linalg.norm(LocMaxA-LocMaxB))
            line.append(100 * (VolA['volume'] -VolB['volume']) /VolA['volume'])
            line.append( 100 * (VolA['long_axis'] - VolB['long_axis']) / VolA['long_axis'])
            line.append(100 * (VolA['minor_axis_1'] - VolB['minor_axis_1']) / VolA['minor_axis_1'])
            line.append(100 * (VolA['minor_axis_2'] - VolB['minor_axis_2']) / VolA['minor_axis_2'])

            

            def showmatmap(ax,MatMap):
                im=ax.imshow(MatMap[sz[0]//2,:,:].T,cmap=plt.cm.Spectral_r,alpha=0.35,extent=ex,vmin=3,vmax=7)
            
                values = np.unique(MatMap[sz[0]//2,:,:].ravel())
                values=values[values>=3]
                colors = [ im.cmap(im.norm(value)) for value in values]
                # create a patch (proxy artist) for every color 
                labels=['other','brain generic','white matter','gray matter','csf']
                patches = [ mpatches.Patch(color=colors[i],alpha=0.35,label=labels[i] ) for i in range(len(values)) ]
                ax.legend(handles=patches, loc=2,framealpha=1,facecolor='w',fontsize=10) # bbox_to_anchor=(1.05, 1), borderaxespad=0. )
            
            DataCollection.append(line)
            
            maxTemp=1.0
            sz=A['TempEndFUS'].shape

            plt.rcParams['font.size']=14
            
            fig=plt.figure(figsize=(10,10))

            grid = ImageGrid(fig, 111,          # as in plt.subplot(111)
                 nrows_ncols=(2,2),
                 axes_pad=(0.15,0.35),
                 share_all=True,
                 cbar_location="right",
                 cbar_mode="edge",
                 cbar_size="7%",
                 cbar_pad=0.15,
                 )
            
            ax1=grid[2]
            ex=[A['y_vec'].min(),A['y_vec'].max(),A['z_vec'].max(),A['z_vec'].min()]
            
            tmap=A['TempEndFUS'][sz[0]//2,:,:].copy()
            tmap=np.ma.masked_where(tmap<tmap.max()*0.15,tmap)
            ax1.imshow(tmap.T,cmap=plt.cm.jet,vmin=0.0,vmax=maxTemp,extent=ex)
            showmatmap(ax1,A['MaterialMap'])
            
            ax1.set_title('Temperature - homogenous',fontsize=12)
            ax1.set_ylabel('Z (mm)')
            ax1.set_xlabel('X (mm)')
            
            ax2=grid[3]
            tmap=B['TempEndFUS'][sz[0]//2,:,:].copy()
            tmap=np.ma.masked_where(tmap<tmap.max()*0.15,tmap)
            tc=ax2.imshow(tmap.T,cmap=plt.cm.jet,vmin=0.0,vmax=maxTemp,extent=ex)
            showmatmap(ax2,B['MaterialMap'])
            # put those patched as legend-handles into the legend
            ax2.set_title('Temperature - segmented',fontsize=12)
            
            # plt.colorbar(tc)
            cb=ax2.cax.colorbar(tc)
            cb.set_label('a.u.')
            ax2.cax.toggle_label(True)
            # ax2.set_yticks([])
            ax2.set_xlabel('X (mm)')


            ax1=grid[0]
            ex=[A['y_vec'].min(),A['y_vec'].max(),A['z_vec'].max(),A['z_vec'].min()]
            
            tmap=A['Intensity'][sz[0]//2,:,:].copy()
            tmap=np.ma.masked_where(tmap<tmap.max()*0.15,tmap)
            ax1.imshow(tmap.T,cmap=plt.cm.jet,vmin=0.0,vmax=maxIntensity,extent=ex)
            showmatmap(ax1,A['MaterialMap'])
            
            ax1.set_title('I$_{{SPPA}}$ - homogenous',fontsize=12)
            ax1.set_ylabel('Z (mm)')
            
            
            ax2=grid[1]
            tmap=B['Intensity'][sz[0]//2,:,:].copy()
            tmap=np.ma.masked_where(tmap<tmap.max()*0.15,tmap)
            tc=ax2.imshow(tmap.T,cmap=plt.cm.jet,vmin=0.0,vmax=maxIntensity,extent=ex)
            showmatmap(ax2,B['MaterialMap'])
            # put those patched as legend-handles into the legend
            ax2.set_title('I$_{{SPPA}}$ - segmented', fontsize=12)
            
            # plt.colorbar(tc)
            cb=ax2.cax.colorbar(tc)
            cb.set_label('W/cm$^2$')
            ax2.cax.toggle_label(True)
            # ax2.set_yticks([])
            ax2.set_xlabel('X (mm)')
            
            plt.suptitle('Location: '+ID,y=0.93)
            # plt.tight_layout(w_pad=0)

            
            bname=os.path.dirname(ThermalName)+os.sep+'plots'
            if not os.path.isdir(bname):
                os.makedirs(bname)
            
            fname=bname+os.sep+ID+'-Comparison.pdf'
            fig.savefig(fname,bbox_inches='tight')
            if not bKeepPlotsOpen:
                plt.close('all')
        Headers=['ID','Max. Isppa generic','Max. Isppa segmented','Max. temp. generic','Max. temp. segmented',\
                 'Difference temp.','losses generic','losses segmented',\
                'Distance focal centroid','Distance focal max','Difference volume','Difference acoustic long axis',\
                'Difference acoustic width 1','Difference acoustic width 2',
                'Distance focal centroid thermal','Distance focal max thermal','Difference volume thermal','Difference thermal long axis',\
                'Difference thermal width 1','Difference thermal width 2']
        ds=pd.DataFrame(DataCollection, columns=Headers)
        ds = ds.set_index(['ID'])
        ds.to_csv(self.CSVFile)
        self.DS=ds

 
    def DO_SUMMARY(self):
        if hasattr(self,'DS'):
            ds=self.DS
        else:
            ds=pd.read_csv(self.CSVFile)

        print('Avg/std abs. difference temperature',np.mean(ds['Difference temp.']),np.std(ds['Difference temp.']))
        LossesA=ds['losses generic']
        LossesB=ds['losses segmented']
        diffLosses=np.abs(100*(LossesA-LossesB)/LossesA)
        print('Avg/std losses',np.mean(diffLosses),np.std(diffLosses))
        print('Avg/std abs. difference volume',np.mean(np.abs(ds['Difference volume'])),np.std(np.abs(ds['Difference volume'])))
        print('Avg/std distance centroid',np.mean(ds['Distance focal centroid']),np.std(ds['Distance focal centroid']))
        print('Avg/std abs. difference thermal volume',np.mean(np.abs(ds['Difference volume thermal'])),np.std(np.abs(ds['Difference volume thermal'])))
        print('Avg/std distance thermal centroid',np.mean(ds['Distance focal centroid thermal']),np.std(ds['Distance focal centroid thermal']))


class BenchmarkDomain(object):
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
        BData={'MaterialMap':self.MaterialMap,
               'SpatialStep':self.SpatialStep,
               'Materials':self.Materials,
               'TestType':self.TestType}
        SaveToH5py(BData,fname)

def RunCombinationBenchMark1(XlsInput=os.getcwd()+os.sep+'TablePropertiesSimulationsV5.xlsx',
                            ComputingDevice='M3',
                            BasePath=os.getcwd()+os.sep+'OutputDir',
                            PPW=6,
                            ID ='Test',
                            BenchmarkTestFile=os.getcwd()+os.sep+'BENCH_INPUT.h5'):

    
    df=pd.read_excel(XlsInput).ffill(axis=0)

    mux = pd.MultiIndex.from_frame(df[['TissueType','Property','Classifier']])

    df=pd.DataFrame(df['Value'].values,index=mux,columns=['Value']).sort_index()

    #we convert attenuation from dB to Neper
    for k in df.index.unique('TissueType'):
        df.loc[(k,'Attenuation'),'Value']=df.loc[k,'Attenuation']['Value'].values*100/(20*np.log10(np.exp(1)))
        if k=='Skull':
            df.loc[(k,'Absorption'),'Value']=df.loc[k,'Absorption']['Value'].values*100/(20*np.log10(np.exp(1)))

    print(df)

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

            FinalOutDir=f'Benchmark1_Oct28_2026_{PPW}PPW'+os.sep
            os.makedirs(FinalOutDir,exist_ok=True)

            fullname = FinalOutDir+fname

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
            C.CreateBenchmark1(BenchMarkMaterialWater=BenchMarkMaterialWater,
                               BenchMarkMaterial1=BenchMarkMaterial1)

            C.SaveBenchmark(BenchmarkTestFile)
    
            S=ALL_SIM(ID,
                            BasePath,
                            T1W,
                            ComputingDevice,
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
def RunCombinationBenchMark2(XlsInput=os.getcwd()+os.sep+'TablePropertiesSimulationsV5.xlsx',
                            ComputingDevice='M3',
                            BasePath=os.getcwd()+os.sep+'OutputDir',
                            PPW=6,
                            ID ='Test',
                            BenchmarkTestFile=os.getcwd()+os.sep+'BENCH_INPUT.h5'):
    df=pd.read_excel(XlsInput).ffill(axis=0)

    mux = pd.MultiIndex.from_frame(df[['TissueType','Property','Classifier']])

    df=pd.DataFrame(df['Value'].values,index=mux,columns=['Value']).sort_index()

    #we convert attenuation and absorption from dB to Neper
    for k in df.index.unique('TissueType'):
        df.loc[(k,'Attenuation'),'Value']=df.loc[k,'Attenuation']['Value'].values*100/(20*np.log10(np.exp(1)))
        if k=='Skull':
            df.loc[(k,'Absorption'),'Value']=df.loc[k,'Absorption']['Value'].values*100/(20*np.log10(np.exp(1)))
    print(df)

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

                FinalOutDir=f'Benchmark2_Oct28_2026_{PPW}PPW'+os.sep
                os.makedirs(FinalOutDir,exist_ok=True)

                fullname = FinalOutDir+fname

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

            
def AnalysisBenchMark(XlsInput=os.getcwd()+os.sep+'TablePropertiesSimulationsV5.xlsx',
                      AdjustedIsspa=60,benchtype=2,PPW=6):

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
    df=pd.read_excel(XlsInput).ffill(axis=0)

    mux = pd.MultiIndex.from_frame(df[['TissueType','Property','Classifier']])

    df=pd.DataFrame(df['Value'].values,index=mux,columns=['Value']).sort_index()

    #we convert attenuation and absorption from dB to Neper
    for k in df.index.unique('TissueType'):
        df.loc[(k,'Attenuation'),'Value']=df.loc[k,'Attenuation']['Value'].values*100/(20*np.log10(np.exp(1)))
        if k=='Skull':
            df.loc[(k,'Absorption'),'Value']=df.loc[k,'Absorption']['Value'].values*100/(20*np.log10(np.exp(1)))
    print(df)
    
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
                fullname = f'Benchmark{benchtype}_Oct28_2026_{PPW}PPW/'+fname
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

def GenerateReportsBenchmark(PPW=6,infix='Oct 28 2026',benchtype=2):
    Fb2,Ob2=AnalysisBenchMark(PPW=PPW,benchtype=benchtype)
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
        ax.set_xticklabels(ax.get_xticklabels(), rotation=65, ha="right")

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
    fig.savefig(f'BabelBrain_Benchmark{benchtype}-{PPW}PPW-{infix}.png',dpi=300,bbox_inches='tight')
    fig.savefig(f'BabelBrain_Benchmark{benchtype}-{PPW}PPW-{infix}.pdf',bbox_inches='tight')
    fig.savefig(f'BabelBrain_Benchmark{benchtype}-{PPW}PPW-{infix}.svg',bbox_inches='tight')
    db.set_index(['Type']).sort_index().to_excel(f'Benchmark{benchtype}-{infix}-{PPW}PPW.xlsx')
    db.set_index(['Type']).sort_index().to_csv(f'Benchmark{benchtype}-{infix}-{PPW}PPW.csv')
