from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_demo_scores_a_client():
    entry = Path(__file__).resolve().parents[1] / 'streamlit_app.py'
    app = AppTest.from_file(str(entry), default_timeout=30).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert [metric.label for metric in app.metric] == [
        'Probability of subscribing', 'Recommended action'
    ]
    assert app.metric[1].value in {'CALL', 'SKIP'}
