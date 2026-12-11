import pytest
from app.models.schemas import FluidNCSettings
from app.cnc.fluidnc_client import FluidNCClient

@pytest.mark.anyio
async def test_fluidnc_mock_controller():
    settings = FluidNCSettings(use_mock=True)
    client = FluidNCClient(settings)

    status = await client.get_status()
    assert status.connected is True
    assert status.is_mock is True
    assert status.state == "Idle"

    # Send a move command to mock controller
    cmd_res = await client.send_command("G1 X25.4 Y12.2 Z0.0 F1200")
    assert cmd_res["status"] == "ok"

    updated_status = await client.get_status()
    assert updated_status.mpos == (25.4, 12.2, 0.0)

def test_fluidnc_status_parser():
    settings = FluidNCSettings(use_mock=False)
    client = FluidNCClient(settings)

    raw_grbl = "<Run|MPos:15.200,42.800,0.000|FS:1500,0|Pn:P>"
    parsed = client.parse_grbl_status(raw_grbl)

    assert parsed.state == "Run"
    assert parsed.mpos == (15.2, 42.8, 0.0)
    assert parsed.feed_rate == 1500.0
    assert parsed.is_mock is False
