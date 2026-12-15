# Common Imaging Mass Spectrometry softwares

## **Common IMS Converter**

Converts Ionoptika V3, IONTOF BIF6, imzML, and HDF5 (Common file structure) imaging mass spectrometry data into a common HDF5 file format. 

Features:  
- Mass spectral alignment (per image alignment)  
		lock-mass alignment using linear or lon-linear regression  
		Manual alignment (spectral bin removal or insertion)  
- Peak detection (single or batch) with built in visual tuning  
  	Two main peak picking modes: sumspectra (image unaware) or spatial concensus (image aware)    
  	Per range control (peak detection range, Gaussian smoothing settings, peak limit, peak filtering criteria)  
- Peak picking result preview  
  	Peak filtering  
		Manual peak deletion
- Continuous conversion  
  	Converts data to HDF5 format without peak picking  
	


### How to install 
### Automated  
The automated installer uses Windows Powershell to creates a isolated python environment in the same folder as the .bat file and downloads the required python tools to run the converter after confirmation by the user.  

Just double click on *run_v3_converter.bat*  

**NOTE: Requires Windows Smart App Controller to be disabled in order to work.**

## **Common IMS Viewer**

## AI DISCLAIMER
These softwares were created with assistants from chatGPT. 
