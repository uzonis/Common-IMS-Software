"""Non-GUI regression tests for external-interface discovery and descriptors."""
import json
import tempfile
from pathlib import Path

from common_ims_viewer.external_processing import (
    _candidate_interfaces,
    describe_external_interface,
    discover_external_interfaces,
)


VALID = r'''
import json, sys
D={"protocol_version":1,"name":"Mock Processor","version":"1.2","description":"test","supports_multiple_experiments":True,"parameters":[{"name":"n","type":"int","default":2}],"outputs":[{"name":"images","type":"image_stack"}]}
if "--describe" in sys.argv:
    print(json.dumps(D)); raise SystemExit(0)
raise SystemExit(2)
'''

INVALID = r'''
import json, sys
if "--describe" in sys.argv:
    print(json.dumps({"protocol_version":99,"name":"Too New","parameters":[],"outputs":[]})); raise SystemExit(0)
raise SystemExit(2)
'''

with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    valid_dir = root / "group" / "processor"
    valid_dir.mkdir(parents=True)
    valid_script = valid_dir / "external_interface.py"
    valid_script.write_text(VALID, encoding="utf-8")

    invalid_dir = root / "bad"
    invalid_dir.mkdir()
    (invalid_dir / "external_interface.py").write_text(INVALID, encoding="utf-8")

    ignored = root / ".venv"
    ignored.mkdir()
    (ignored / "external_interface.py").write_text(VALID, encoding="utf-8")

    candidates = _candidate_interfaces(root)
    assert valid_script.resolve() in candidates
    assert not any(".venv" in str(path) for path in candidates)

    descriptor = describe_external_interface(valid_script)
    assert descriptor["name"] == "Mock Processor"
    assert descriptor["parameters"][0]["name"] == "n"
    assert descriptor["_processor_dir"] == str(valid_dir.resolve())

    processors, errors = discover_external_interfaces(root)
    assert [item["name"] for item in processors] == ["Mock Processor"]
    assert len(errors) == 1 and "unsupported protocol_version" in errors[0]

print("EXTERNAL PROCESSING DISCOVERY TEST OK")
