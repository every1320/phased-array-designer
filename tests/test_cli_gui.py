import json
from pathlib import Path

import pytest

from padesigner.cli import main, parse_values
from padesigner.config import DesignInput

ROOT = Path(__file__).resolve().parents[1]


def test_parse_values():
    assert parse_values("0:10:2.5") == [0.0, 2.5, 5.0, 7.5, 10.0]
    assert parse_values("24,26,28") == [24.0, 26.0, 28.0]


def test_cli_run_creates_files(tmp_path):
    out = tmp_path / "o"
    rc = main(["run", "--nx", "6", "--ny", "4", "--element", "patch", "--theta0", "20",
               "--sigma-phase", "5", "--trials", "30", "--scan", "-o", str(out)])
    assert rc == 0
    for name in ("result.json", "pattern_cuts.csv", "excitation.csv", "config.yaml", "pattern_cuts.png",
                 "uv_map.png", "excitation.png", "scan.csv", "scan.png", "montecarlo.png"):
        assert (out / name).exists(), name
    data = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert data["input"]["nx"] == 6 and "directivity_dbi" in data["metrics"]
    # the saved config reproduces the same result
    rc = main(["run", "-c", str(out / "config.yaml"), "-o", str(tmp_path / "o2"), "--no-png"])
    assert rc == 0
    d2 = json.loads((tmp_path / "o2" / "result.json").read_text(encoding="utf-8"))
    assert d2["metrics"]["directivity_dbi"] == pytest.approx(data["metrics"]["directivity_dbi"], abs=1e-12)


def test_cli_other_commands(tmp_path):
    assert main(["sweep", "theta0", "0:30:15", "--nx", "8", "--ny", "8", "-o", str(tmp_path / "s")]) == 0
    assert (tmp_path / "s" / "sweep.csv").exists()
    assert main(["synth", "--gain", "20", "--f0", "27", "-o", str(tmp_path / "y")]) == 0
    assert (tmp_path / "y" / "synth_config.yaml").exists()
    assert main(["patch", "--f0", "27", "--er", "3", "--h", "0.25"]) == 0
    assert main(["init", str(tmp_path / "c.yaml")]) == 0
    assert main(["run", "-c", str(tmp_path / "c.yaml"), "--no-files"]) == 0
    with pytest.raises(SystemExit):
        main(["run", "--nx", "0", "--no-files"])


@pytest.mark.parametrize("cmd", ["run", "sweep", "synth", "patch", "validate", "init", "gui"])
def test_cli_help_screens(cmd, capsys):
    """Every command prints its -h help without errors (a % in help strings must be written %%)."""
    with pytest.raises(SystemExit) as ex:
        main([cmd, "-h"])
    assert ex.value.code == 0
    assert "usage" in capsys.readouterr().out


def test_cli_azel(tmp_path, capsys):
    out = tmp_path / "az"
    assert main(["run", "--nx", "8", "--ny", "4", "--az", "20", "--el", "-10", "--scan", "--scan-axis", "el0",
                 "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "steering Az 20°, El -10° (definition A)" in text and "axis El0 (Az0 fixed)" in text
    assert "az_cut_db" in (out / "pattern_cuts.csv").read_text(encoding="utf-8")
    data = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert data["input"]["steer_mode"] == "az_el" and data["input"]["az0_deg"] == 20.0
    assert main(["run", "-c", str(out / "config.yaml"), "--no-files"]) == 0
    assert "steering Az 20°, El -10°" in capsys.readouterr().out
    # ranges starting with a negative number are read as values
    assert main(["sweep", "el0", "-20:20:20", "--az", "10", "--nx", "4", "--ny", "4", "--no-files"]) == 0
    assert main(["sweep", "az0", "-10,0,10", "--nx", "4", "--ny", "4", "--no-files"]) == 0
    with pytest.raises(SystemExit):
        main(["run", "--az", "10", "--theta0", "5", "--no-files"])
    with pytest.raises(SystemExit):
        main(["run", "--az", "89", "--el", "89", "--no-files"])


def test_gui_cli_command_azel():
    from padesigner.gui import cli_command
    cmd = cli_command(DesignInput(steer_mode="az_el", az0_deg=0.0, el0_deg=15.0, azel_conv="B"))
    assert "--az 0 --el 15 --azel-conv B" in cmd and "--theta0" not in cmd
    cmd = cli_command(DesignInput(theta0_deg=30.0, phi0_deg=45.0))
    assert "--theta0 30 --phi0 45" in cmd and "--az" not in cmd


def test_gui_smoke():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 8
    at.number_input(key="nx").set_value(12)
    at.selectbox(key="element").set_value("patch")
    at.slider(key="az0_deg").set_value(30.0)
    at.slider(key="el0_deg").set_value(-10.0)
    at.run()
    assert not at.exception
    assert any("Steering Az 30°, El -10°" in m.value for m in at.markdown)
    assert [m.label for m in at.metric][2:4] == ["HPBW Azimuth", "HPBW Elevation"]
    # switching to θ/φ must carry the same beam direction over (Az 30, El -10, definition A → θ0 31.47, φ0 -19.43)
    at.radio(key="steer_mode").set_value("theta_phi")
    at.run()
    assert not at.exception
    assert at.slider(key="theta0_deg").value == 31.5
    assert at.slider(key="phi0_deg").value == -19.0
    at.slider(key="theta0_deg").set_value(30.0)
    at.run()
    assert not at.exception
    assert [m.label for m in at.metric][2:4] == ["HPBW scan plane", "HPBW orthogonal"]
    at.radio(key="steer_mode").set_value("az_el")
    at.run()
    assert not at.exception
    assert at.slider(key="az0_deg").value == 28.5      # θ0 30°, φ0 -19° → Az 28.6°, El -9.4°
    assert at.slider(key="el0_deg").value == -9.5
    for label in ("Run sweep", "Run inverse design", "Run validation"):
        btn = [b for b in at.button if b.label.startswith(label)]
        assert btn, label
        btn[0].click()
        at.run()
        assert not at.exception, label
    at.number_input(key="sigma_phase_deg").set_value(5.0)
    at.run()
    [b for b in at.button if b.label == "Run Monte Carlo"][0].click()
    at.run()
    assert not at.exception


# ---------------- Secure defaults ----------------

def test_gui_command_secure_defaults():
    from padesigner.cli import (
        SECURE_STREAMLIT_OPTIONS,
        gui_command,
        secure_streamlit_env,
    )
    cmd = gui_command(8600)
    pairs = dict(zip(cmd[::1], cmd[1::1]))
    assert pairs["--browser.gatherUsageStats"] == "false"
    assert pairs["--server.address"] == "localhost"
    assert pairs["--server.showEmailPrompt"] == "false"
    assert pairs["--client.toolbarMode"] == "minimal"
    assert pairs["--server.port"] == "8600"
    env = secure_streamlit_env({})
    assert env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"
    assert env["STREAMLIT_SERVER_ADDRESS"] == "localhost"
    assert len(env) == len(SECURE_STREAMLIT_OPTIONS)


def test_secure_options_old_streamlit():
    """Essential secure options are kept even on versions without showEmailPrompt, such as Streamlit 1.33."""
    from padesigner.cli import SECURE_STREAMLIT_OPTIONS, gui_command, secure_options
    old = set(SECURE_STREAMLIT_OPTIONS) - {"server.showEmailPrompt"}
    opts = secure_options(old)
    assert "server.showEmailPrompt" not in opts
    assert opts["browser.gatherUsageStats"] == "false"
    assert opts["server.address"] == "localhost"
    cmd = gui_command(8501, True, opts)
    assert "--server.showEmailPrompt" not in cmd and "--browser.gatherUsageStats" in cmd


def test_streamlit_options_exist():
    """The essential secure options must exist in the installed Streamlit; the rest are used when available (guards against typos)."""
    from streamlit import config

    from padesigner.cli import SECURE_STREAMLIT_OPTIONS, secure_options
    known = set(config._config_options_template)
    for key in ("browser.gatherUsageStats", "server.address"):
        assert key in known, key
    opts = secure_options(known)
    assert set(opts) <= known
    assert set(SECURE_STREAMLIT_OPTIONS) - set(opts) <= {"server.showEmailPrompt", "client.toolbarMode"}


def test_repo_streamlit_config():
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["browser"]["gatherUsageStats"] is False
    assert cfg["server"]["address"] == "localhost"
    assert cfg["server"]["showEmailPrompt"] is False
    assert cfg["client"]["toolbarMode"] == "minimal"


def test_engine_has_no_network_code():
    """The engine and GUI sources use no networking modules."""
    import re
    banned = re.compile(r"^\s*(import|from)\s+(socket|urllib|http|requests|httpx|aiohttp|ftplib|smtplib)\b", re.M)
    for f in (ROOT / "src" / "padesigner").glob("*.py"):
        assert not banned.search(f.read_text(encoding="utf-8")), f.name


def test_gui_security_banner():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    from streamlit import config
    orig = (config.get_option("browser.gatherUsageStats"), config.get_option("server.address"))

    def run_with(stats, addr):
        config.set_option("browser.gatherUsageStats", stats)
        config.set_option("server.address", addr)
        at = st_testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.run()
        assert not at.exception
        warned = any("Check security settings" in w.value for w in at.warning)
        secure = any("Secure mode" in c.value for c in at.sidebar.caption)
        return warned, secure

    try:
        assert run_with(True, None) == (True, False)          # Streamlit defaults → warning
        assert run_with(False, "0.0.0.0") == (True, False)    # bound to all interfaces → warning
        assert run_with(False, "localhost") == (False, True)  # secure settings → secure-mode caption
    finally:
        config.set_option("browser.gatherUsageStats", orig[0])
        config.set_option("server.address", orig[1])
