"""Load the editable Pygubu shell; mount scientific widgets into stable hosts."""
from pathlib import Path
from tkinter import ttk
import pygubu

UI_FILE=Path(__file__).resolve().parents[1]/'ui/viewer.ui'
PROCESSING_UI_FILE=UI_FILE.with_name('processing.ui')


def build_shell(view):
    builder=pygubu.Builder()
    builder.add_from_file(str(UI_FILE))
    shell=builder.get_object('main_shell',view)
    shell.pack(fill='both',expand=True)
    builder.connect_callbacks(view)
    view.ui_builder=builder
    for name in ('undo_button','redo_button','stop_button'):
        setattr(view,name,builder.get_object(name));getattr(view,name).state(['disabled'])
    info=builder.get_object('experiment_info')
    info.configure(textvariable=view.info_var)
    def fit(event=None):
        if info.winfo_exists():
            width=max(40,info.winfo_width()-4)
            if int(float(info.cget('wraplength') or 0))!=width:info.configure(wraplength=width)
    info.bind('<Configure>',fit,add='+')
    view.info_label=info
    view.notebook=builder.get_object('main_notebook')
    view.viewer_tab=ttk.Frame(view.notebook);view.experiment_tab=ttk.Frame(view.notebook)
    view.notebook.add(view.viewer_tab,text='Viewer');view.notebook.add(view.experiment_tab,text='Experiment')
    view.notebook.bind('<<NotebookTabChanged>>',view._tab_changed)
    builder.get_object('status_label').configure(textvariable=view.status_var)


def build_plot_panes(view):
    builder=view.ui_builder
    paned=builder.get_object('viewer_panes',view.viewer_tab)
    paned.pack(fill='both',expand=True)
    return (paned,*(builder.get_object(name) for name in ('spectrum_host','image_host','side_host')))


def build_processing_form(view,parent):
    from .analysis import METHODS,PREPROCESSING,INTENSITY_NORMALIZATIONS
    builder=pygubu.Builder();builder.add_from_file(str(PROCESSING_UI_FILE))
    builder.get_object('processing_form',parent)
    view.processing_ui_builder=builder
    get=builder.get_object
    for id,var,values in [('region_combo',view.main_region_var,('Whole image','Active ROI')),
            ('normalization_combo',view.main_normalization_var,INTENSITY_NORMALIZATIONS),
            ('preprocess_combo',view.main_preprocess_var,PREPROCESSING),
            ('method_combo',view.main_method_var,METHODS)]:
        get(id).configure(textvariable=var,values=values)
    view.main_mass_entries=[get('mass_min'),get('mass_max')]
    for entry,var in zip(view.main_mass_entries,(view.main_mass_min_var,view.main_mass_max_var)):
        entry.configure(textvariable=var)
    view.main_normalization_combo=get('normalization_combo');view.main_method_combo=get('method_combo')
    view.main_method_combo.bind('<<ComboboxSelected>>',view._main_method_changed)
    view.main_parameters_frame=get('parameters_host')
    view._main_parameter_cache={};view._main_method_changed()
    view.main_run_button=get('run_analysis_button');view.main_run_button.configure(command=view.start_main_analysis)
    view.main_stop_button=get('stop_analysis_button');view.main_stop_button.configure(command=view.stop_main_analysis,state='disabled')
    view.main_progress=get('analysis_progress');get('analysis_status').configure(textvariable=view.main_status_var)
