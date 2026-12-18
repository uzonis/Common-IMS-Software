"""Headless smoke check for GUI Stop peak-table generation state handling."""
import threading
from converter.gui.review_mixin import ReviewMixin

class Button:
    def __init__(self): self.state_value = None
    def state(self, value): self.state_value=value[0]

class Label:
    def __init__(self): self.text=''
    def config(self, **kw): self.text=kw.get('text',self.text)

class Thread:
    def is_alive(self): return True

class Fake(ReviewMixin):
    def log(self, value): self.logs.append(value)


def test_stop():
    view=Fake()
    view.preview_cancel_event=threading.Event()
    view.preview_thread=Thread()
    view.preview_btn=Button()
    view.stop_peak_btn=Button()
    view.preview_status=Label()
    view.region_progress_label=Label()
    view.status_bar=Label()
    view.logs=[]
    view.pending_per_file_conversion_plan='anything'
    view.pending_per_file_start_after_review=True
    view._start_peak_generation_ui()
    assert view.stop_peak_btn.state_value=='!disabled'
    view.stop_peak_generation()
    assert view.preview_cancel_event.is_set()
    assert view.stop_peak_btn.state_value=='disabled'
    assert view.pending_per_file_conversion_plan is None
    assert view.pending_per_file_start_after_review is False
    assert 'Stopping' in view.preview_status.text
    view._preview_cancelled()
    assert view.preview_btn.state_value=='!disabled'
    assert 'incomplete' in view.preview_status.text
    assert view.stop_peak_btn.state_value=='disabled'

if __name__=='__main__':
    test_stop()
    print('Stop peak-table generation GUI test passed')
