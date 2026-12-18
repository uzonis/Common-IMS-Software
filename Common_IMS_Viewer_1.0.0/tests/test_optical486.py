import hashlib
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from matplotlib.backend_bases import MouseEvent

from common_ims_viewer.optical_geometry import (registered_points,point_fraction,resized_transform,
                                               crop_pixel_bounds,cropped_transform,moved_crop)
from test_viewer480_gui import gui,settle


@pytest.mark.parametrize('angle',[0,30,90,137])
def test_rotated_registration_fraction_roundtrip(angle):
    geometry=(10.,-3.,7.,12.,angle)
    fractions=np.array([[0,0],[1,1],[.1,.8],[.7,.2]])
    actual=np.array([point_fraction(geometry,point) for point in registered_points(geometry,fractions)])
    np.testing.assert_allclose(actual,fractions,atol=2e-15)


@pytest.mark.parametrize('angle',[0,30,90,137])
@pytest.mark.parametrize('handle,start,end,unchanged,opposite',[
    ('E',[1,.5],[1.4,.8],3,[[0,0],[0,1]]),
    ('W',[0,.5],[-.4,.2],3,[[1,0],[1,1]]),
    ('N',[.5,0],[.8,-.4],2,[[0,1],[1,1]]),
    ('S',[.5,1],[.2,1.4],2,[[0,0],[1,0]])])
def test_edge_stretch_is_independent_and_opposite_edge_stays_registered(angle,handle,start,end,unchanged,opposite):
    geometry=(10.,-3.,7.,12.,angle)
    initial,final=registered_points(geometry,[start,end])
    resized=resized_transform(geometry,handle,initial,final)
    assert resized[unchanged]==pytest.approx(geometry[unchanged],abs=1e-12)
    changed=2 if unchanged==3 else 3
    assert resized[changed]==pytest.approx(geometry[changed]*1.4)
    np.testing.assert_allclose(registered_points(resized,opposite),registered_points(geometry,opposite),atol=1e-12)


@pytest.mark.parametrize('angle',[0,37,90,155])
def test_cropping_and_reset_preserve_world_positions_of_source_pixels(angle):
    geometry=(10.,20.,100.,80.,angle);old=(0,0,200,160);new=(40,16,160,144)
    cropped=cropped_transform(geometry,old,new)
    global_pixels=np.array([[40,16],[160,144],[80.5,90.5]])
    original_fractions=global_pixels/[200,160]
    cropped_fractions=(global_pixels-[40,16])/[120,128]
    np.testing.assert_allclose(registered_points(geometry,original_fractions),
                               registered_points(cropped,cropped_fractions),atol=3e-14)
    np.testing.assert_allclose(cropped_transform(cropped,new,old),geometry,atol=3e-14)


def test_crop_can_remove_more_than_half_from_one_edge():
    assert crop_pixel_bounds((80,100,4),(70,10,5,20))==(70,4,90,64)


@pytest.mark.parametrize('percentages',[(60,60,0,0),(0,0,80,30),(np.nan,0,0,0),(-1,0,0,0),(101,0,0,0)])
def test_invalid_crop_bounds_rejected(percentages):
    with pytest.raises(ValueError):crop_pixel_bounds((80,100,4),percentages)


def test_crop_edge_and_move_keep_other_dimensions_and_clamp():
    assert moved_crop((.2,.1,.8,.9),'E',(.3,.5),(.01,.01))==(.2,.1,1.,.9)
    assert moved_crop((.2,.1,.8,.9),'N',(.5,-.3),(.01,.01))==(.2,0.,.8,.9)
    left,top,right,bottom=moved_crop((.2,.1,.8,.9),'MOVE',(4,-5),(.01,.01))
    np.testing.assert_allclose((left,top,right,bottom),(.4,0,1,.8))


def load_optical(view,tmp_path,monkeypatch):
    from common_ims_viewer import optical
    source=np.arange(80*100*4,dtype='u1').reshape(80,100,4);source[:,:,3]=255
    path=tmp_path/'optical.png';Image.fromarray(source).save(path)
    monkeypatch.setattr(optical.filedialog,'askopenfilename',lambda **kwargs:str(path))
    view.load_optical_image()
    return path,source


def gesture(view,start,end,key=None):
    for name,point in (('button_press_event',start),('motion_notify_event',end),('button_release_event',end)):
        x,y=view.ax_img.transData.transform(point)
        event=MouseEvent(name,view.img_canvas,x,y,button=1,key=key)
        view.img_canvas.callbacks.process(name,event)


@pytest.mark.parametrize('angle',[0,40,90])
@pytest.mark.parametrize('handle,start,end,unchanged',[
    ('E',[1,.5],[1.3,.5],3),('S',[.5,1],[.5,1.3],2)])
def test_actual_edge_drags_change_width_or_height_independently(gui,tmp_path,monkeypatch,angle,handle,start,end,unchanged):
    root,view,_,errors=gui;_,source=load_optical(view,tmp_path,monkeypatch)
    view.optical_rotation_var.set(angle);view.optical_edit_var.set(True);view.optical_mouse_mode_var.set('Stretch')
    view.update_optical_overlay();view.ax_img.set_xlim(-3,6);view.ax_img.set_ylim(5,-4)
    settle(root);view.img_canvas.draw()
    assert view._optical_bounds_line.get_visible() and view._optical_bounds_handles.get_visible()
    assert view._optical_bounds_line.get_linestyle()==':'
    before=view._optical_geometry();a,b=registered_points(before,[start,end])
    gesture(view,a,b);settle(root)
    after=view._optical_geometry();changed=2 if unchanged==3 else 3
    assert after[unchanged]==pytest.approx(before[unchanged],abs=1e-12)
    assert after[changed]==pytest.approx(before[changed]*1.3,rel=.01)
    assert view._image_pan is None and view._optical_drag is None and view._optical_handle_drag is None
    np.testing.assert_array_equal(view.optical_source,source)
    view.optical_edit_var.set(False);settle(root)
    assert not view._optical_bounds_line.get_visible() and not errors


@pytest.mark.parametrize('angle',[0,35,90])
def test_crop_drag_apply_reset_and_cancel_are_non_destructive(gui,tmp_path,monkeypatch,angle):
    root,view,_,errors=gui;path,source=load_optical(view,tmp_path,monkeypatch)
    digest=hashlib.sha256(path.read_bytes()).digest()
    view.optical_rotation_var.set(angle);view.update_optical_overlay()
    view.ax_img.set_xlim(-3,6);view.ax_img.set_ylim(5,-4);settle(root);view.img_canvas.draw()
    before=view._optical_geometry();roi_before=view.rois[0].mask.copy()
    view.open_optical_crop_dialog();settle(root)
    assert view._optical_crop_bounds_line.get_visible() and not view._optical_bounds_line.get_visible()
    a,b=registered_points(before,[[1,.5],[.6,.5]])
    gesture(view,a,b,key='shift');settle(root)
    selected=view._optical_selected_pixel_bounds()
    assert selected==(0,0,60,80)
    np.testing.assert_array_equal(view.rois[0].mask,roi_before)
    assert view._image_pan is None
    view.apply_optical_crop();settle(root)
    assert not view._optical_crop_editing and view._optical_crop_dialog is None
    np.testing.assert_array_equal(view._cropped_optical(),source[:,:60])
    after=view._optical_geometry()
    np.testing.assert_allclose(registered_points(before,[[0,0],[.6,1]]),
                               registered_points(after,[[0,0],[1,1]]),atol=2e-12)
    view.reset_optical_crop();settle(root)
    np.testing.assert_allclose(view._optical_geometry(),before,atol=2e-12)
    np.testing.assert_array_equal(view._cropped_optical(),source)
    view.open_optical_crop_dialog();settle(root)
    gesture(view,a,b);view.close_optical_crop_dialog();settle(root)
    np.testing.assert_allclose(view._optical_geometry(),before,atol=2e-12)
    np.testing.assert_array_equal(view._cropped_optical(),source)
    assert hashlib.sha256(path.read_bytes()).digest()==digest and not errors


def test_optical_crop_undo_redo_and_remove_cleanup(gui,tmp_path,monkeypatch):
    root,view,_,errors=gui;_,source=load_optical(view,tmp_path,monkeypatch)
    view.optical_edit_var.set(True);view.update_optical_overlay();settle(root)
    view.open_optical_crop_dialog();view._optical_crop_selection=(.2,.1,.8,.9);view.apply_optical_crop();settle(root)
    np.testing.assert_array_equal(view._cropped_optical(),source[8:72,20:80])
    view.undo();settle(root);np.testing.assert_array_equal(view._cropped_optical(),source)
    view.redo();settle(root);np.testing.assert_array_equal(view._cropped_optical(),source[8:72,20:80])
    view.open_optical_crop_dialog();settle(root);view.remove_optical_image();settle(root)
    assert view._optical_crop_dialog is None and not view._optical_crop_editing and view.optical_source is None
    assert not view._optical_bounds_line.get_visible() and not view._optical_crop_bounds_line.get_visible()
    assert not errors


def test_closing_experiment_closes_owned_optical_crop_without_stale_callbacks(gui,tmp_path,monkeypatch):
    root,view,_,errors=gui;load_optical(view,tmp_path,monkeypatch)
    callback_errors=[]
    root.report_callback_exception=lambda *details:callback_errors.append(details)
    view.optical_edit_var.set(True);view.open_optical_crop_dialog();settle(root)
    dialog=view._optical_crop_dialog
    assert dialog.winfo_exists()
    root.close_current_experiment();settle(root)
    assert not dialog.winfo_exists() and not view.winfo_exists()
    assert view._optical_crop_dialog is None and not callback_errors and not errors


def test_invalid_numeric_crop_controls_fail_cleanly_before_opening_dialog(gui,tmp_path,monkeypatch):
    root,view,_,errors=gui;load_optical(view,tmp_path,monkeypatch)
    view.optical_crop_left_var.set(70);view.optical_crop_right_var.set(40)
    view.open_optical_crop_dialog();settle(root)
    assert view._optical_crop_dialog is None and errors
    errors.clear();view.optical_crop_left_var.set(0);view.optical_crop_right_var.set(0)
    view.open_optical_crop_dialog();settle(root)
    assert view._optical_crop_dialog.winfo_exists() and not errors
    view.close_optical_crop_dialog()
