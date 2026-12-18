"""Peak picking/highlighting for plotted processing spectra in their own units."""
import numpy as np
from matplotlib.font_manager import FontProperties
from .peak_label_layout import _wrap_pixels


class ProcessingSpectrumMixin:
    def _hide_processing_hover(self):
        for name in ('processing_hover_marker','processing_hover_annotation'):
            artist=getattr(self,name,None)
            if artist is not None:artist.set_visible(False)

    def _processing_spectrum_hit(self,event,threshold_px=10):
        axis=getattr(self,'ax_roi_results',None)
        if (axis is None or not axis.get_visible() or not self._is_roi_spectrum_axis(event.inaxes)
                or event.xdata is None or getattr(event,'x',None) is None):return None
        hits=[]
        for item in getattr(self,'_dp_plotted_spectra',[]):
            x,y=item['x'],item['y']
            if not len(x):continue
            insertion=int(np.searchsorted(x,event.xdata))
            candidates=np.arange(max(0,insertion-2),min(len(x),insertion+2))
            if not len(candidates):continue
            positions=axis.transData.transform(np.column_stack((x[candidates],y[candidates])))
            dx=np.abs(positions[:,0]-float(event.x))
            for index,position,distance in zip(candidates,positions,dx):
                if not np.isfinite(position).all() or distance>threshold_px:continue
                dy=abs(float(event.y)-position[1]) if getattr(event,'y',None) is not None else 0.
                hits.append((distance,dy,dict(mz=float(x[index]),value=float(y[index]),
                    label=item['label'],color=item['color'],distance_y=dy)))
        if not hits:return None
        nearest=min(value[0] for value in hits)
        return min((value for value in hits if value[0]<=nearest+1),key=lambda value:value[1])[2]

    def _fit_hover_box(self,artist):
        """Wrap a complete hover label and keep its box in the figure, not axes."""
        full=artist.get_text();artist._full_hover_text=full
        renderer=self.spec_canvas.get_renderer()
        artist.set_parse_math(False);artist.set_clip_on(False);artist.set_clip_path(None)
        artist.set_annotation_clip(False)
        artist.set_text(_wrap_pixels(full,max(12,self.spec_fig.bbox.width-24),renderer,
                                    FontProperties(size=artist.get_fontsize())))
        artist.set_position((8,8))
        artist.update_positions(renderer)
        artist.update_bbox_position_size(renderer)
        patch=artist.get_bbox_patch()
        bounds=patch.get_window_extent(renderer) if patch is not None else artist.get_window_extent(renderer)
        frame=self.spec_fig.bbox
        dx=max(frame.xmin+5-bounds.xmin,0)+min(frame.xmax-5-bounds.xmax,0)
        dy=max(frame.ymin+5-bounds.ymin,0)+min(frame.ymax-5-bounds.ymax,0)
        artist.set_position((8+dx*72/self.spec_fig.dpi,8+dy*72/self.spec_fig.dpi))
        artist.update_positions(renderer)
        artist.update_bbox_position_size(renderer)

    def _processing_spectrum_hover(self,event):
        hit=self._processing_spectrum_hit(event)
        if hit is None:return False
        # The twin axis receives mouse events for both sets of spectra. Prefer
        # a closer original ROI trace when one is actually under the cursor.
        pidx=self._snap_peak(event)
        if pidx is not None and self._roi_spectra_by_name:
            name,value=self._roi_source_at_peak(event,pidx)
            if name is not None and getattr(event,'y',None) is not None:
                ypixel=self.ax_roi.transData.transform((self.data.mz[pidx],value))[1]
                if abs(ypixel-event.y)+2<hit['distance_y']:return False
        if not hasattr(self,'processing_hover_marker'):
            self.processing_hover_marker,=self.ax_roi_results.plot([],[],marker='o',
                linestyle='None',markersize=6,markerfacecolor='none',zorder=10,visible=False)
            self.processing_hover_annotation=self.ax_roi_results.annotate('',xy=(0,0),xytext=(8,8),
                textcoords='offset points',fontsize=max(6,self.graph_font_size_var.get()-1),
                bbox=dict(boxstyle='round,pad=.25',facecolor='white',edgecolor='grey',alpha=.95),
                visible=False,zorder=11,annotation_clip=False)
        self.processing_hover_marker.set_data([hit['mz']],[hit['value']])
        self.processing_hover_marker.set_color(hit['color']);self.processing_hover_marker.set_visible(True)
        annotation=self.processing_hover_annotation
        annotation.set_fontsize(max(6,self.graph_font_size_var.get()-1))
        annotation.xy=(hit['mz'],hit['value'])
        identification=self.peak_annotations.get(self._peak_key(hit['mz']),'')
        annotation.set_text(f"m/z {self._format_mz(hit['mz'])}\nLoading / intensity {hit['value']:.6g}"
                            +(f'\n{identification}' if identification else ''))
        annotation.set_visible(True);self._fit_hover_box(annotation)
        self.hover_peak_marker.set_visible(False);self.hover_annotation.set_visible(False)
        self.roi_hover_peak_marker.set_visible(False);self.roi_hover_annotation.set_visible(False)
        self.status_var.set(f"{hit['label']} | m/z {self._format_mz(hit['mz'])} | value {hit['value']:.6g}"
                            +(f' | {identification}' if identification else ''))
        self.spec_canvas.draw_idle()
        return True
