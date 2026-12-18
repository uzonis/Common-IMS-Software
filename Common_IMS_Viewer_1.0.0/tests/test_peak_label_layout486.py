import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from common_ims_viewer.peak_label_layout import place_full_peak_label


def plot(*,width=7,height=4,logarithmic=False):
    figure=Figure(figsize=(width,height),dpi=100);FigureCanvasAgg(figure)
    axis=figure.add_subplot();axis.set_xlim(100,200)
    if logarithmic:axis.set_yscale('log');axis.set_ylim(.1,1000)
    else:axis.set_ylim(0,100)
    figure.canvas.draw()
    return figure,axis,figure.canvas.get_renderer()


def compact(text):return ''.join(text.split())


@pytest.mark.parametrize('logarithmic',[False,True])
def test_complete_identification_is_wrapped_not_cropped(logarithmic):
    figure,axis,renderer=plot(logarithmic=logarithmic)
    annotation='Phosphatidylcholine PC(16:0/18:1) [M+H]+ Identification from reference library'
    artist=axis.text(0,0,'',fontsize=7,rotation=90)
    before=(axis.get_xlim(),axis.get_ylim())
    tip=3 if logarithmic else 40
    occupied=[]
    assert place_full_peak_label(artist,150,tip,'150.123456',annotation,axis,renderer,occupied=occupied)
    assert compact(artist.get_text())==compact('150.123456  '+annotation)
    assert '…' not in artist.get_text() and len(occupied)==1
    assert artist.get_bbox_patch() is not None
    assert occupied[0].ymin>=axis.transData.transform((150,tip))[1]+3.9
    assert occupied[0].xmax<=axis.bbox.xmax and occupied[0].ymax<=axis.bbox.ymax
    assert (axis.get_xlim(),axis.get_ylim())==before


@pytest.mark.parametrize('mz',[100.1,199.9])
def test_text_box_near_zoom_edge_remains_complete_and_in_bounds(mz):
    figure,axis,renderer=plot(width=4,height=3)
    label=axis.text(0,0,'')
    annotation='Long lipid identification with formula C42H82NO8P'
    occupied=[]
    assert place_full_peak_label(label,mz,10,'123.456789',annotation,axis,renderer,occupied=occupied)
    bounds=occupied[0]
    assert bounds.xmin>=axis.bbox.xmin and bounds.xmax<=axis.bbox.xmax
    assert compact(label.get_text())==compact('123.456789 '+annotation)


def test_neighboring_labels_use_separate_complete_boxes():
    figure,axis,renderer=plot(width=8,height=5)
    occupied=[]
    for mz in (140,142,144):
        artist=axis.text(0,0,'')
        assert place_full_peak_label(artist,mz,10,f'{mz}.000000','Identified lipid species',
                                     axis,renderer,occupied=occupied)
        assert compact(artist.get_text())==compact(f'{mz}.000000 Identified lipid species')
    for index,box in enumerate(occupied):
        assert not any(box.overlaps(other) for other in occupied[index+1:])


def test_impossibly_small_space_hides_whole_label_without_truncation():
    figure,axis,renderer=plot(width=2,height=1)
    artist=axis.text(0,0,'')
    full='A very long identification '*100
    limits=(axis.get_xlim(),axis.get_ylim())
    assert not place_full_peak_label(artist,150,99.999,'150.000000',full,axis,renderer)
    assert not artist.get_visible()
    assert artist._full_peak_label_text=='150.000000  '+full
    assert artist.get_text()=='150.000000  '+full
    assert (axis.get_xlim(),axis.get_ylim())==limits


def test_mass_only_label_can_rotate_and_stays_above_peak():
    figure,axis,renderer=plot()
    artist=axis.text(0,0,'')
    occupied=[]
    assert place_full_peak_label(artist,150,20,'150.123456','',axis,renderer,occupied=occupied)
    assert artist.get_rotation()==90
    assert occupied[0].ymin>=axis.transData.transform((150,20))[1]+3.9


def test_relayout_after_zoom_keeps_identification_and_does_not_change_limits():
    figure,axis,renderer=plot()
    label=axis.text(0,0,'');annotation='PC 34:1 [M+Na]+ reference identification'
    assert place_full_peak_label(label,150,45,'150.123456',annotation,axis,renderer)
    axis.set_xlim(149.9,150.1);axis.set_ylim(0,80);figure.canvas.draw()
    before=(axis.get_xlim(),axis.get_ylim())
    assert place_full_peak_label(label,150,45,'150.123456',annotation,axis,figure.canvas.get_renderer())
    assert compact(label.get_text())==compact('150.123456 '+annotation)
    assert (axis.get_xlim(),axis.get_ylim())==before


def test_long_unbroken_identifier_is_preserved_across_wraps():
    figure,axis,renderer=plot()
    label=axis.text(0,0,'');annotation='IDENTIFIER_'+('abcdefgh123456'*15)
    assert place_full_peak_label(label,150,10,'150.123456',annotation,axis,renderer)
    assert compact(label.get_text())==compact('150.123456 '+annotation)


def test_short_panel_tries_font_floor_without_dropping_identification():
    figure=Figure(figsize=(4,3),dpi=100);FigureCanvasAgg(figure)
    axis=figure.add_axes((.1,.1,.7,.6))  # A 280 × 180-pixel spectrum panel.
    axis.set_xlim(101.6,102.);axis.set_ylim(0,100)
    figure.canvas.draw();renderer=figure.canvas.get_renderer()
    artist=axis.text(0,0,'');occupied=[]
    before=(axis.get_xlim(),axis.get_ylim())
    assert place_full_peak_label(artist,101.8,90,'101.8000','Long annotation test',
                                 axis,renderer,fontsize=9,occupied=occupied)
    assert 6<=artist.get_fontsize()<=9
    assert artist.get_rotation()==90
    assert compact(artist.get_text())==compact('101.8000 Long annotation test')
    # Vertical text goes beside a tall peak when there is insufficient headroom.
    assert occupied[0].ymin>=axis.bbox.ymin
    assert occupied[0].ymax<=axis.bbox.ymax
    assert (axis.get_xlim(),axis.get_ylim())==before
