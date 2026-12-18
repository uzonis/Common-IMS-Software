from pathlib import Path
from converter.output_paths import reserve_output_path

def test_same_stem_reserves_both_companions_and_never_overwrites(tmp_path):
    reserved=set()
    first=reserve_output_path('a/sample.meta','ionoptika_v3',tmp_path,reserved)
    (tmp_path/'sample_Data_2.h5').write_text('existing')
    second=reserve_output_path('b/sample.meta','ionoptika_v3',tmp_path,reserved)
    third=reserve_output_path('c/sample.meta','ionoptika_v3',tmp_path,reserved)
    assert [Path(p).name for p in (first,second,third)]==['sample_Data.h5','sample_Data_3.h5','sample_Data_4.h5']
    assert (tmp_path/'sample_Data_2.h5').read_text()=='existing'

def test_second_input_uses_two(tmp_path):
    reserved=set()
    reserve_output_path('a/same.meta','ionoptika_v3',tmp_path,reserved)
    assert Path(reserve_output_path('b/same.meta','ionoptika_v3',tmp_path,reserved)).name=='same_Data_2.h5'
