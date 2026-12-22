# Common Imaging Mass Spectrometry softwares

## **Common IMS Converter**  

Converts Ionoptika V3, IONTOF BIF6, imzML, and HDF5 (Common file structure) imaging mass spectrometry data into a common HDF5 file format. 

Features:  
- Mass spectral alignment (per image alignment)  
		lock-mass alignment using linear or non-linear regression  
		Manual alignment (spectral bin removal or insertion)  
- Peak detection (single or batch) with built in visual tuning  
  	Two main peak picking modes: sumspectra (image unaware) or spatial concensus (image aware)    
  	Per range control (peak detection range, Gaussian smoothing settings, peak limit, peak filtering criteria)  
- Peak picking result preview  
  	Peak filtering  
	Manual peak deletion
- Continuous conversion  
  	Converts data to HDF5 format without peak picking  

More info to come!  

### How to read HDF5 data 
**Version 1.3.2**  
Python  
``` 
import h5py  
import matplotlib.pyplot as plt  
data = r"path/to/data.h5"  
with h5py.File(data) as f:  
    mz = f["centroid/mass_range/mz"][:]  
    intensities = f[“/centroid/layer/1/intensity”][:]  
    tic_spectra = f[“/centroid/layer/1/tic_spectra”][:]  
    tic_image = f["centroid/layer/1/tic_image"][:]  
    xpixels = f.attrs["xpixels"]  
    ypixels = f.attrs["ypixels"]   
``` 

MATLAB    
``` 
h5file = 'path/to/data.h5;   
tic_image = double(h5read(h5file, '/centroid/layer/1/tic_image'));   
tic_spectra = double(h5read(h5file, '/centroid/layer/1/tic_spectra'));   
intensity = double(h5read(h5file, '/centroid/layer/1/intensity'));   
mz = double(h5read(h5file, '/centroid/mass_range/mz'));   
xpixels = double(h5readatt(h5file, '/', 'xpixels'));   
ypixels = double(h5readatt(h5file, '/', 'ypixels'));   
```  


## **Common IMS Viewer**  
Viewing and image analysis software for IMS data stored in the common HDF5 format.  

Features:  
- Batch processing  
  	Peak area extraction  
	ROI extraction (same pixel locations in multiple images)  
- Statistical Image analysis  
	PCA, K-means, UMAP, NMF  
- Ion image viewing
  	TIC, RMS and reference normalization (also applies to viewed mass spectrum)  
	Coloured overlays  
	Image analysis result overlay (PCA, K-means, UMAP, NMF)
- Image measurement  
	Distance  
	ROI area  
- Region of interest (ROI)   
	Extract peak areas  
	ROI 1 - ROI 2 comparison  
- Peak identification  
	Online databases (LIPID MAPS, Pubchem)  
	Offline databases (LIPID MAPS and more)  
	Custom databases (CSV file, see template file (to be uploaded))  
- Sessions based (save a session and come back to it later)  
  	Crash recovery  

More info to come!  

The E-means code demonstrates the usage of using the external interface (early development) for IMS analysis. 
``` 
Bessa, Swann, et al. "e-means: outperforming k-means (in one-tenth the epochs)." arXiv preprint arXiv:2611.09501 (2026).
```    

## Supported Python version
3.14  

## Supported operating systems  
Windows  
Linux  

## How to run  
Common IMS Converter and Common IMS Viewer are both compiled into executable written in C for easy of use. Files coming soon!  

## How to install  
### Automated installation    
The automated installer uses Windows PowerShell to creates a isolated python environment in the same folder as the .bat file and downloads the required python tools to run the converter or viewing software after confirmation by the user.  

Double click on *run_converter.bat* (Windows) or *run_converter.sh* (Linux) to setup the Common IMS Converter or *run_viewer.bat* (Windows) or *run_viewer.sh* (Linux) to setup the Common IMS Viewer.   

**NOTE: Requires Windows Smart App Controller to be disabled in order to work.**  

### Manual installation  
Create a local python environment by opening a terminal window in the parent folder for the converter or viewing software (depending on which you want to install) and run these commands:     

**Windows (PowerShell)**:  
```
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install -r requirements.txt
```
**Linux (Bash)**:  
```
# Create a virtual environment
python3 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate

# Install dependencies
python -m pip install -r requirements.txt
```

## AI DISCLAIMER
These software were created with assistants from chatGPT. 
