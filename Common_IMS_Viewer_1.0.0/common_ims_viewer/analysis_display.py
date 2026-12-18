"""Built-in results displayed on the main ion-image and ROI-spectrum axes."""
import tkinter as tk
import numpy as np
from .analysis_plots import cluster_colours
from .processing_spectrum import ProcessingSpectrumMixin


def component_title(metadata, index):
    method=metadata['method']
    if method=='PCA':
        ratios=metadata.get('explained_variance_ratio',[])
        variance=f' ({100*ratios[index]:.2f}% explained variance)' if index<len(ratios) else ''
        return f'PCA component {index+1}'+variance
    if method=='k-means':return f'Distance to cluster {index+1}'
    return f'{method} '+('coordinate' if method=='UMAP' else 'component')+f' {index+1}'


class AnalysisDisplayMixin(ProcessingSpectrumMixin):
    def _main_display_active(self):
        return bool(getattr(self,'_main_result',None) is not None
                    and hasattr(self,'main_show_results_var') and self.main_show_results_var.get())

    def _main_selected_result(self):
        selection=self.main_results_list.curselection()
        index=selection[0] if selection else 0
        return self._main_result_items[min(index,len(self._main_result_items)-1)]

    def _main_result_selection_changed(self,event=None):
        if self._main_result is None:return
        self.main_show_results_var.set(True)
        self._main_redraw_results()

    def _main_redraw_results(self):
        self._dp_refresh_image_overlay()
        self._dp_refresh_spectrum_overlay()

    def _main_refresh_image_overlay(self):
        """Return True when a built-in image takes priority over external overlays."""
        active=self._main_display_active()
        artist=getattr(self,'_main_image_artist',None)
        if not active:
            if artist is not None and artist.get_visible():
                artist.set_visible(False);self.ion_artist.set_visible(True)
                self.colorbar.update_normal(self.ion_artist)
                self.colorbar.set_label('Intensity')
                self.ax_img.set_title(self.last_image_title);self._fit_image_title()
            return False
        for external in self._dp_image_overlay_artists:external.set_visible(False)
        kind,index,label=self._main_selected_result()
        data=self._main_result;metadata=self._main_metadata
        image=np.full(metadata['image_shape'],np.nan)
        image.ravel()[data['pixels']]=data['labels']+1 if kind=='labels' else data['scores'][:,index]
        if artist is None:
            artist=self.ax_img.imshow(np.zeros((2,2)),origin='upper',interpolation='nearest',
                                      aspect='equal',zorder=2.5)
            self._main_image_artist=artist
        artist.set_data(np.ma.masked_invalid(image))
        artist.set_extent((-.5,image.shape[1]-.5,image.shape[0]-.5,-.5))
        opacity=float(np.clip(self.main_result_opacity_var.get(),0,1))
        artist.set_alpha(opacity);artist.set_visible(True);self.ion_artist.set_visible(opacity<1)
        if kind=='labels':
            cmap,norm,ticks=cluster_colours(data['factors'].shape[0])
            artist.set_cmap(cmap);artist.set_norm(norm)
        else:
            from matplotlib.colors import Normalize
            artist.set_cmap('coolwarm' if metadata['method']=='PCA' else 'viridis')
            lo,hi=self._dp_robust_limits(image);artist.set_norm(Normalize(lo,hi));ticks=None
        self.colorbar.update_normal(artist)
        if ticks is not None:self.colorbar.set_ticks(ticks)
        self.colorbar.set_label('Cluster' if kind=='labels' else 'Score / coordinate')
        title=label+f"\nLayer {metadata['layer']} | {metadata.get('region','')}"
        self._main_image_title=title
        self.ax_img.set_title(title);self._fit_image_title()
        self.img_canvas.draw_idle()
        return True

    def _main_spectrum_items(self):
        """Inline items consumed by the same renderer as external spectra."""
        kind,index,label=self._main_selected_result()
        data=self._main_result;metadata=self._main_metadata
        if not len(data['factors']):return []
        indices=range(len(data['factors'])) if kind=='labels' else [index]
        cmap=cluster_colours(len(data['factors']))[0] if metadata['method']=='k-means' else None
        return [dict(mz=data['mz'],intensity=data['factors'][i],representation='centroid',
                     label=(f'Cluster {i+1} centre (preprocessed units)' if cmap is not None
                            else component_title(metadata,i)),
                     color=cmap(i) if cmap is not None else '#1f77b4') for i in indices]

    def view_main_results(self,focus_kind=None):
        if self._main_result is None:return
        self.main_show_results_var.set(True);self._main_redraw_results()
        self.notebook.select(self.viewer_tab)
        canvas=self.spec_canvas if focus_kind=='spectrum' else self.img_canvas
        canvas.get_tk_widget().focus_set()

    def view_main_result_plot(self,kind):
        if kind not in ('map','spectrum'):return
        self.view_main_results(focus_kind=kind)
