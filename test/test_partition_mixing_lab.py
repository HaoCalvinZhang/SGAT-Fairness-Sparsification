import subprocess
from shutil import which

import pytest

from src.lab import html
from src.storage import ROOT


@pytest.mark.parametrize("live", [False, True])
def test_mixing_setting_reaches_partition_config_and_replays(live):
    page = html(live, catalog=False)
    for field in (
        "mixing_target",
        "mixing_metric",
        "mixing_attribute",
        "w_mixing",
        "min_part_mixing",
    ):
        assert f'id="{field}"' in page
    assert "partitionMixingConfig(c);return c;" in page
    assert "displayMixingAudit(box,c,p)" in page
    assert "let inputs=all.map(k=>config(k));" in page
    assert "partitionMixingCLI(c)+" in page


@pytest.mark.skipif(not which("node"), reason="JavaScript runtime required")
def test_browser_partition_objective_and_fixed_baselines():
    # Exercise the actual standalone engine wired into the exported lab.
    page = html(False, catalog=False)
    start = page.index("const LIVE=false;")
    engine = page[start : page.index("</script>", start)]
    source = (ROOT / "visual/partition_mixing.js").read_text()
    checks = (ROOT / "test/partition_mixing_checks.js").read_text()
    subprocess.run(["node", "-"], input=engine + source + checks, text=True, check=True)
