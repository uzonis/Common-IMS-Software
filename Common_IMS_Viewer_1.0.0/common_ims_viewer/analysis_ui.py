"""Main preprocessing/analysis panel and cancellable subprocess integration."""
from __future__ import annotations
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import uuid
import zipfile
import numpy as np

from .analysis import METHODS, PREPROCESSING, INTENSITY_NORMALIZATIONS, DEFAULT_RANDOM_SEED, processing_description
from .analysis_history import context_key,source_signature,read_history,record_result,load_result
from .analysis_display import AnalysisDisplayMixin, component_title
from .constants import APP_TITLE
from .external_processing import _external_run_root
from .responsive import FlowFrame, scrollbars, OutlineListbox

PARAMETERS = {
    'PCA': [('components','Components',3), ('seed','Random seed',DEFAULT_RANDOM_SEED)],
    'k-means': [('clusters','Clusters',3), ('n_init','Initializations',10),
                ('max_iter','Maximum iterations',300), ('seed','Random seed',DEFAULT_RANDOM_SEED)],
    'UMAP': [('components','Dimensions',2), ('neighbors','Neighbours',15),
             ('min_dist','Minimum distance',.1), ('metric','Distance metric','euclidean'), ('seed','Random seed',DEFAULT_RANDOM_SEED)],
    'NMF': [('components','Components',3), ('max_iter','Maximum iterations',400),
            ('tol','Tolerance',.0001), ('seed','Random seed',DEFAULT_RANDOM_SEED)],
}


class AnalysisMixin(AnalysisDisplayMixin):
    def build_processing_tabs(self, parent):
        self.processing_notebook=ttk.Notebook(parent)
        self.processing_notebook.pack(fill=tk.BOTH,expand=True)
        self.processing_main_tab=ttk.Frame(self.processing_notebook)
        self.processing_external_tab=ttk.Frame(self.processing_notebook)
        self.processing_notebook.add(self.processing_main_tab,text='Main')
        self.processing_notebook.add(self.processing_external_tab,text='External data processing')
        self.build_data_processing_tab(self.processing_external_tab)
        self._build_main_processing(self.processing_main_tab)

    def _build_main_processing(self,parent):
        self.main_method_var=tk.StringVar(value='PCA')
        self.main_normalization_var=tk.StringVar(value='None')
        self.main_preprocess_var=tk.StringVar(value='Mean-centering')
        self.main_region_var=tk.StringVar(value='Whole image')
        self.main_mass_min_var=tk.StringVar();self.main_mass_max_var=tk.StringVar()
        self._main_plot_windows=[]
        self.main_show_results_var=tk.BooleanVar(value=False)
        self.main_result_opacity_var=tk.DoubleVar(value=1.0)
        self._main_history_paths=[]
        self.main_status_var=tk.StringVar(value='Uses stored spectra from the viewed layer. Analysis and display normalization are independent.')
        self._main_process=None;self._main_cancelled=False;self._main_result=None
        self._main_queue=queue.Queue();self._main_run_dir=None
        self.bind('<Destroy>',self._main_destroyed,add='+')
        from .designer_ui import build_processing_form
        build_processing_form(self,parent)
        results=ttk.LabelFrame(parent,text='Results',padding=4);results.pack(fill=tk.BOTH,expand=True)
        self.main_history_var=tk.StringVar()
        ttk.Label(results,text='Saved runs for this method / source layer:').pack(anchor='w')
        self.main_history_combo=ttk.Combobox(results,textvariable=self.main_history_var,state='readonly')
        self.main_history_combo.pack(fill=tk.X,pady=(2,4))
        self.main_history_combo.bind('<<ComboboxSelected>>',self._main_history_selected)
        self.main_result_note=tk.StringVar()
        ttk.Label(results,textvariable=self.main_result_note,wraplength=275).pack(fill=tk.X,pady=3)
        listframe=ttk.Frame(results);listframe.pack(fill=tk.BOTH,expand=True)
        self.main_results_list=OutlineListbox(listframe,height=6,exportselection=False)
        self.main_results_list.pack(fill=tk.BOTH,expand=True);scrollbars(self.main_results_list)
        self.main_results_list.bind('<Double-1>',lambda e:self.view_main_results())
        self.main_results_list.bind('<<ListboxSelect>>',self._main_result_selection_changed)
        ttk.Checkbutton(results,text='Show results in ion image / ROI spectra',variable=self.main_show_results_var,
                        command=self._main_redraw_results).pack(fill=tk.X,pady=3)
        ttk.Label(results,text='Result image opacity:').pack(anchor='w',pady=(3,0))
        self.main_opacity_slider=ttk.Scale(results,from_=0,to=1,variable=self.main_result_opacity_var,
            command=lambda value:self._main_refresh_image_overlay())
        self.main_opacity_slider.pack(fill=tk.X)
        self._main_plot_buttons={}
        ttk.Button(results,text='Load saved analysis ZIP…',command=self.load_saved_main_results).pack(fill=tk.X,pady=(4,0))
        self.main_save_button=ttk.Button(results,text='Save analysis results…',command=self.save_main_results,state=tk.DISABLED)
        self.main_save_button.pack(fill=tk.X,pady=(4,0))
        ttk.Label(parent,text='Analysis dependencies: python -m pip install -r requirements-analysis.txt\nNMF accepts None or Log1p preprocessing.',wraplength=275).pack(fill=tk.X,pady=5)

    def _main_method_changed(self,event=None):
        for child in self.main_parameters_frame.winfo_children():child.destroy()
        method=self.main_method_var.get()
        self.main_parameter_vars=self._main_parameter_cache.setdefault(method,{key:tk.StringVar(value=str(value)) for key,_,value in PARAMETERS[method]})
        for row,(key,label,_) in enumerate(PARAMETERS[method]):
            ttk.Label(self.main_parameters_frame,text=label).grid(row=row,column=0,sticky='w',pady=3)
            if key=='metric':
                entry=ttk.Combobox(self.main_parameters_frame,textvariable=self.main_parameter_vars[key],state='readonly',
                                    values=('euclidean','cosine','manhattan'),width=12)
            else:entry=ttk.Entry(self.main_parameters_frame,textvariable=self.main_parameter_vars[key],width=12)
            entry.grid(row=row,column=1,sticky='ew',padx=(4,0))
        self.main_parameters_frame.columnconfigure(1,weight=1)
        if hasattr(self,'main_results_list') and self.data:self._restore_main_history()

    def start_main_analysis(self):
        if not self.data or self._main_process is not None:return
        try:
            lo=float(self.main_mass_min_var.get()) if self.main_mass_min_var.get().strip() else float(self.data.mz[0])
            hi=float(self.main_mass_max_var.get()) if self.main_mass_max_var.get().strip() else float(self.data.mz[-1])
            memory=float(self._global_settings.get('analysis_memory_mib',1024))
            if not np.isfinite([lo,hi,memory]).all() or lo>hi or memory<=0:raise ValueError('Enter a valid m/z interval and a positive memory allowance.')
            count=np.count_nonzero((self.data.mz>=lo)&(self.data.mz<=hi))
            if not count:raise ValueError('The m/z interval contains no mass bins.')
            if self.main_region_var.get()=='Active ROI':
                roi=self._active_roi_obj()
                if roi is None:raise ValueError('Create/select an ROI first.')
                pixels=np.flatnonzero(roi.mask.ravel());region=roi.name
            else:pixels=np.arange(self.data.n_pixels);region='Whole image'
            if len(pixels)<2:raise ValueError('Select at least two pixels.')
            estimate=len(pixels)*count*8*8/1024**2
            if estimate>memory:raise ValueError(f'Estimated dense working memory: {estimate:.0f} MiB; allowance: {memory:g} MiB. Narrow the m/z range, choose an ROI, or increase the allowance.')
            method=self.main_method_var.get();pre=self.main_preprocess_var.get()
            normalization=self.main_normalization_var.get()
            if normalization not in INTENSITY_NORMALIZATIONS:raise ValueError('Choose a valid intensity normalization.')
            if method=='NMF' and pre not in ('None','Log1p'):raise ValueError('NMF needs non-negative data. Choose None or Log1p preprocessing.')
            settings={key:var.get() for key,var in self.main_parameter_vars.items()}
            run=_external_run_root()/('main_'+uuid.uuid4().hex);run.mkdir(parents=True)
            request={'source':str(Path(self.current_file).resolve()),'representation':self.data.representation,
                'source_signature':source_signature(self.current_file),'context_key':self._main_context_key(),
                'layer':self.current_layer,'mass_range':[lo,hi],'memory_mib':memory,'region':region,
                'method':method,'intensity_normalization':normalization,'preprocessing':pre,'settings':settings}
            np.save(run/'pixels.npy',pixels,allow_pickle=False)
            (run/'request.json').write_text(json.dumps(request,indent=2),encoding='utf-8')
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
            # Use this application's package, even if launched from another cwd.
            env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0) if os.name=='nt' else 0
            process=subprocess.Popen([sys.executable,'-B','-u','-m','common_ims_viewer.analysis_worker',str(run/'request.json')],
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env,
                creationflags=creationflags)
        except Exception as exc:
            messagebox.showerror(APP_TITLE,str(exc),parent=self);return
        self._main_run_dir=run;self._main_cancelled=False;self._main_process=process
        self._main_queue=queue.Queue();events=self._main_queue
        self.main_run_button.configure(state=tk.DISABLED);self.main_stop_button.configure(state=tk.NORMAL)
        self.main_status_var.set('Starting analysis…');self.main_progress.start(15)
        def collect():
            log=[]
            try:
                for line in process.stdout:
                    log.append(line);events.put(('progress',line.strip()))
                process.stdout.close();returncode=process.wait()
                (run/'analysis.log').write_text(''.join(log),encoding='utf-8')
            except Exception as exc:
                log.append(f'Could not collect analysis output: {exc}')
                if process.poll() is None:process.terminate()
                process.wait();returncode=1
            events.put(('done',(returncode,''.join(log))))
        threading.Thread(target=collect,daemon=True,name='main-analysis-log').start()
        self.after(100,self._poll_main_analysis)

    def stop_main_analysis(self):
        process=getattr(self,'_main_process',None)
        if process is not None:
            self._main_cancelled=True
            if process.poll() is None:process.terminate()
            self.main_status_var.set('Stopping analysis…')

    def _main_destroyed(self,event):
        if event.widget is self:self.stop_main_analysis()

    def _clear_main_result(self):
        self.main_show_results_var.set(False)
        self._main_result=None
        self._main_redraw_results()
        self.main_results_list.delete(0,tk.END)
        self.main_save_button.configure(state=tk.DISABLED)
        for button in self._main_plot_buttons.values():button.configure(state=tk.DISABLED)
        self.main_result_note.set('No saved result for this method and source layer.')

    def _reset_main_analysis(self):
        self.stop_main_analysis()
        self._clear_main_result()
        for win in self._main_plot_windows:
            if win.winfo_exists():win._close()
        self._main_plot_windows=[]
        self._restore_main_history()

    def _main_context_key(self):
        return context_key(self.current_file,self.data.representation,self.data.layer_label(self.current_layer))

    def _restore_main_history(self,preferred=None,loaded=None):
        self._clear_main_result()
        self._main_history_paths=[]
        if not self.data:return
        try:
            values=read_history(_external_run_root(),self._main_context_key())
            paths=list(reversed(values.get(self.main_method_var.get(),[])))
            labels=[]
            for value in paths:
                try:
                    metadata=json.loads((Path(value)/'metadata.json').read_text(encoding='utf-8'))
                    labels.append(f"{metadata.get('created_utc',Path(value).name)} | {metadata.get('region','')} | {processing_description(metadata)}")
                    self._main_history_paths.append(Path(value))
                except (OSError,ValueError):continue
            self.main_history_combo.configure(values=labels)
            if not labels:
                self.main_history_var.set('');self.main_status_var.set('No saved result for this method / source layer.');return
            index=self._main_history_paths.index(Path(preferred)) if preferred and Path(preferred) in self._main_history_paths else 0
            self.main_history_combo.current(index)
            self._load_main_results(self._main_history_paths[index],remember=False,loaded=loaded)
        except Exception as exc:
            self.main_status_var.set(f'Could not restore saved analysis: {exc}')

    def _main_history_selected(self,event=None):
        index=self.main_history_combo.current()
        if 0<=index<len(self._main_history_paths):
            try:self._load_main_results(self._main_history_paths[index],remember=False)
            except Exception as exc:messagebox.showerror(APP_TITLE,str(exc),parent=self)

    def _poll_main_analysis(self):
        if not self.winfo_exists():return
        while True:
            try:kind,payload=self._main_queue.get_nowait()
            except queue.Empty:break
            if kind=='progress':
                if not self._main_cancelled:self.main_status_var.set(payload)
                continue
            self._main_process=None;self.main_progress.stop()
            self.main_run_button.configure(state=tk.NORMAL);self.main_stop_button.configure(state=tk.DISABLED)
            code,log=payload
            if self._main_cancelled:self.main_status_var.set('Analysis stopped; source data unchanged.')
            elif code:
                self.main_status_var.set('Analysis failed.')
                messagebox.showerror(APP_TITLE,log[-4500:],parent=self)
            else:
                try:self._load_main_results(self._main_run_dir)
                except Exception as exc:messagebox.showerror(APP_TITLE,f'Could not load analysis results: {exc}',parent=self)
            return
        self.after(100,self._poll_main_analysis)

    def _load_main_results(self,run,remember=True,loaded=None):
        run=Path(run)
        data,metadata=load_result(run) if loaded is None else loaded
        source=metadata['source']
        if metadata.get('source_signature') and source_signature(source)!=metadata['source_signature']:
            raise ValueError('Source file has changed since these results were calculated.')
        key=context_key(source,metadata['representation'],metadata['layer'])
        if metadata.get('context_key') and metadata['context_key']!=key:
            raise ValueError('Saved result context does not match the source file.')
        if remember:record_result(_external_run_root(),key,metadata['method'],run)
        if not self.data or key!=self._main_context_key() or metadata['method']!=self.main_method_var.get():
            del data
            self._restore_main_history();return
        if remember:
            self._restore_main_history(preferred=run,loaded=(data,metadata));return
        self._main_result=data;self._main_metadata=metadata;self._main_result_dir=run
        self.main_normalization_var.set(metadata.get('intensity_normalization','None'))
        self.main_preprocess_var.set(metadata['preprocessing'])
        method=metadata['method']
        for key,value in metadata.get('settings',{}).items():
            if key in self.main_parameter_vars:self.main_parameter_vars[key].set(str(value))
        self.main_results_list.delete(0,tk.END);self._main_result_items=[]
        if len(data['labels']):self._main_result_items.append(('labels',0,'k-means cluster labels (1-based)'))
        for i in range(data['scores'].shape[1]):
            label=component_title(metadata,i)
            self._main_result_items.append(('scores',i,label))
        for _,_,label in self._main_result_items:self.main_results_list.insert(tk.END,label)
        self.main_results_list.selection_set(0)
        self.main_save_button.configure(state=tk.NORMAL)
        for kind,button in self._main_plot_buttons.items():
            enabled=kind=='map' or (kind=='spectrum' and len(data['factors'])>0)
            button.configure(state=tk.NORMAL if enabled else tk.DISABLED)
        note=f"Saved {method} | layer {metadata['layer']} | {metadata.get('region','')} | {processing_description(metadata)}"
        if metadata.get('mass_range'):note+=f" | m/z {metadata['mass_range'][0]:g}–{metadata['mass_range'][1]:g}"
        if method=='UMAP':note+='\nUMAP has embedding coordinates, not a loading spectrum.'
        if method=='k-means':note+='\nCentres are in preprocessed units; centering/standardization can produce negative values.'
        self.main_result_note.set(note)
        message=f"Saved {method}: {metadata['n_pixels']:,} pixels × {metadata['n_features']:,} masses."
        if metadata.get('warnings'):message+=' '+' '.join(metadata['warnings'])
        self.main_status_var.set(message)
        self.main_show_results_var.set(True);self._main_redraw_results()

    def load_saved_main_results(self):
        if not self.data:return
        source=filedialog.askopenfilename(parent=self,title='Load saved analysis results',filetypes=[('Analysis ZIP','*.zip')])
        if not source:return
        run=None
        try:
            run=_external_run_root()/('main_import_'+uuid.uuid4().hex);run.mkdir(parents=True)
            # Fixed destination names avoid archive paths and external links.
            with zipfile.ZipFile(source) as archive:
                for name in ('metadata.json','request.json','results.npz','pixels.npy','analysis.log'):
                    if name not in archive.namelist():
                        if name in ('metadata.json','request.json','results.npz'):raise ValueError(f'Archive is missing {name}.')
                        continue
                    with archive.open(name) as incoming,(run/name).open('wb') as output:shutil.copyfileobj(incoming,output)
            _,metadata=load_result(run)
            key=context_key(metadata['source'],metadata['representation'],metadata['layer'])
            if key!=self._main_context_key():raise ValueError('Open the matching source file, representation and layer before importing these results.')
            self.main_method_var.set(metadata['method']);self._main_method_changed()
            self._load_main_results(run)
        except Exception as exc:
            messagebox.showerror(APP_TITLE,str(exc),parent=self)
            # Only files in our newly created private directory are removed.
            if run is not None:
                for child in run.iterdir():child.unlink()
                run.rmdir()

    def save_main_results(self):
        if self._main_result is None:return
        try:folder=_external_run_root()
        except OSError as exc:
            messagebox.showerror(APP_TITLE,f'Could not open the results folder:\n\n{exc}',parent=self)
            return
        dest=filedialog.asksaveasfilename(parent=self,title='Save analysis results',initialdir=str(folder),defaultextension='.zip',filetypes=[('ZIP','*.zip')])
        if not dest:return
        temporary=None
        try:
            target=Path(dest).resolve()
            source=Path(self._main_metadata['source']).resolve()
            if target==source or (target.exists() and source.exists() and os.path.samefile(target,source)):
                raise ValueError('Analysis results must not overwrite the source HDF5 file.')
            handle,temporary=tempfile.mkstemp(prefix='.'+target.name+'.',suffix='.partial',dir=target.parent)
            os.close(handle)
            with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as archive:
                for name in ('results.npz','metadata.json','request.json','pixels.npy','analysis.log'):
                    path=self._main_result_dir/name
                    if path.exists():archive.write(path,name)
            os.replace(temporary,target);temporary=None
            self.main_status_var.set(f'Saved analysis results: {dest}')
        except Exception as exc:messagebox.showerror(APP_TITLE,str(exc),parent=self)
        finally:
            if temporary is not None:Path(temporary).unlink(missing_ok=True)
