"""Shared categorical colours for analysis images and cluster-centre spectra."""
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import BoundaryNorm, ListedColormap


def cluster_colours(k):
    """One colour and one integer legend tick for every requested cluster."""
    if k<1:raise ValueError('Cluster count must be positive.')
    colours=colormaps['tab20'](np.arange(k)) if k<=20 else colormaps['hsv'](np.arange(k)/k)
    cmap=ListedColormap(colours,name=f'clusters_{k}')
    return cmap,BoundaryNorm(np.arange(.5,k+1.5),k),np.arange(1,k+1)
