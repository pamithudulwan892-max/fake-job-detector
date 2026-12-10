# quick checks: python tests/test_app.py
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from streamlit.testing.v1 import AppTest

from checks import warning_signs
from prep import clean

assert clean("see #URL_ab12# or mail me@x.com") == "see linktoken or mail emailtoken"
assert warning_signs("Pay a registration fee on WhatsApp")
assert not warning_signs("We need an analyst with good SQL skills and two years of experience")

at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
assert not at.exception

at.button[0].click().run()
at.button[2].click().run()
assert not at.exception and "High risk" in at.error[0].value

at.button[1].click().run()
at.button[2].click().run()
assert not at.exception and "No strong signs" in at.success[0].value

at.text_area[0].set_value("too short").run()
at.button[2].click().run()
assert "full ad" in at.warning[0].value

at.text_area[0].set_value("<script>alert(1)</script> $5 & more <b>bold</b> " + "a job ad with many words " * 12).run()
at.button[2].click().run()
assert not at.exception
assert not any("<script>" in m.value for m in at.markdown)
print("all checks passed")
