import re
import logging
import httpx
from typing import Tuple, Optional, Dict, Any
from app.models.schemas import (
    FluidNCSettings,
    FluidNCStatus,
)

logger = logging.getLogger(__name__)

class MockFluidNCController:
    """
    In-memory simulated FluidNC controller for safe offline development,
    dry-runs, and automated testing without connected physical hardware.
    """

    def __init__(self):
        self.state: str = "Idle"
        self.mpos: Tuple[float, float, float] = (0.0, 0.0, 5.0)
        self.wpos: Tuple[float, float, float] = (0.0, 0.0, 5.0)
        self.feed_rate: float = 0.0
        self.active_buffer: int = 128
        self.history: list = []

    def get_status(self) -> FluidNCStatus:
        return FluidNCStatus(
            connected=True,
            state=self.state,
            mpos=self.mpos,
            wpos=self.wpos,
            feed_rate=self.feed_rate,
            is_mock=True,
            message="Mock FluidNC Controller active (simulated offline mode).",
        )

    def execute_command(self, cmd: str) -> Dict[str, Any]:
        self.history.append(cmd)
        clean = cmd.strip()

        # Parse position updates from mock G0/G1 moves
        if clean.startswith("G0") or clean.startswith("G1"):
            x = self.mpos[0]
            y = self.mpos[1]
            z = self.mpos[2]
            for part in clean.split():
                if part.startswith("X"):
                    try: x = float(part[1:])
                    except ValueError: pass
                elif part.startswith("Y"):
                    try: y = float(part[1:])
                    except ValueError: pass
                elif part.startswith("Z"):
                    try: z = float(part[1:])
                    except ValueError: pass
                elif part.startswith("F"):
                    try: self.feed_rate = float(part[1:])
                    except ValueError: pass
            self.mpos = (round(x, 3), round(y, 3), round(z, 3))
            self.wpos = self.mpos

        return {"status": "ok", "response": "ok", "is_mock": True}

class FluidNCClient:
    """
    Client for interacting with FluidNC on ESP32 over local Wi-Fi.
    Supports real HTTP REST endpoints as well as Mock simulation mode.
    """

    def __init__(self, settings: FluidNCSettings):
        self.settings = settings
        self.mock_controller = MockFluidNCController()

    def parse_grbl_status(self, raw_status: str) -> FluidNCStatus:
        """
        Parses FluidNC real-time status string, e.g.:
        <Idle|MPos:10.500,20.000,5.000|FS:1200,0>
        """
        match = re.search(r"<([A-Za-z]+)\|MPos:([-\d.]+),([-\d.]+),([-\d.]+)\|FS:([-\d.]+),", raw_status)
        if match:
            state = match.group(1)
            x = float(match.group(2))
            y = float(match.group(3))
            z = float(match.group(4))
            feed = float(match.group(5))
            return FluidNCStatus(
                connected=True,
                state=state if state in ["Idle", "Run", "Hold", "Alarm"] else "Idle",
                mpos=(x, y, z),
                wpos=(x, y, z),
                feed_rate=feed,
                is_mock=False,
                message=f"Live FluidNC status: {state}",
            )
        return FluidNCStatus(
            connected=True,
            state="Idle",
            mpos=(0.0, 0.0, 0.0),
            wpos=(0.0, 0.0, 0.0),
            feed_rate=0.0,
            is_mock=False,
            message="Raw status received but unparsed.",
        )

    async def get_status(self) -> FluidNCStatus:
        if self.settings.use_mock:
            return self.mock_controller.get_status()

        target_url = f"http://{self.settings.ip_address}:{self.settings.port}/command?cmd=?"
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(target_url)
                if resp.status_code == 200:
                    return self.parse_grbl_status(resp.text)
                else:
                    return FluidNCStatus(
                        connected=False,
                        state="Offline",
                        mpos=(0.0, 0.0, 0.0),
                        wpos=(0.0, 0.0, 0.0),
                        feed_rate=0.0,
                        is_mock=False,
                        message=f"HTTP Error {resp.status_code} from FluidNC",
                    )
        except Exception as e:
            logger.warning(f"Failed to connect to FluidNC at {self.settings.ip_address}: {e}")
            return FluidNCStatus(
                connected=False,
                state="Offline",
                mpos=(0.0, 0.0, 0.0),
                wpos=(0.0, 0.0, 0.0),
                feed_rate=0.0,
                is_mock=False,
                message=f"Connection failed: {str(e)}",
            )

    async def send_command(self, command: str) -> Dict[str, Any]:
        if self.settings.use_mock:
            return self.mock_controller.execute_command(command)

        target_url = f"http://{self.settings.ip_address}:{self.settings.port}/command"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(target_url, params={"commandText": command})
                if resp.status_code == 404 or resp.status_code == 400:
                    resp = await client.get(target_url, params={"cmd": command})
                return {
                    "status": "ok" if resp.status_code == 200 else "error",
                    "code": resp.status_code,
                    "response": resp.text.strip(),
                    "is_mock": False,
                }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Could not reach FluidNC at {self.settings.ip_address}: {str(e)}",
                "is_mock": False,
            }
