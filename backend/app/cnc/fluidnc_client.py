import asyncio
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.models.schemas import FluidNCSettings, FluidNCStatus

logger = logging.getLogger(__name__)

_VALID_STATES = {"Idle", "Run", "Hold", "Alarm", "Home", "Jog", "Door", "Check", "Sleep"}
_RX_BUFFER_BYTES = 128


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
        self.active_buffer: int = _RX_BUFFER_BYTES
        self.history: list = []

    def get_status(self) -> FluidNCStatus:
        return FluidNCStatus(
            connected=True,
            state=self.state if self.state in _VALID_STATES else "Idle",
            mpos=self.mpos,
            wpos=self.wpos,
            feed_rate=self.feed_rate,
            is_mock=True,
            message="Mock FluidNC Controller active (simulated offline mode).",
        )

    def execute_command(self, cmd: str) -> Dict[str, Any]:
        self.history.append(cmd)
        clean = cmd.strip()
        upper = clean.upper()

        # Real-time safety & control commands
        if clean == "\x18" or upper == "M112":
            self.state = "Alarm"
            self.feed_rate = 0.0
            return {"status": "ok", "response": "ALARM:Soft reset / Emergency stop", "is_mock": True}
        if clean == "!":
            self.state = "Hold"
            return {"status": "ok", "response": "ok", "is_mock": True}
        if clean == "~":
            if self.state == "Hold":
                self.state = "Idle"
            return {"status": "ok", "response": "ok", "is_mock": True}
        if upper == "$X":
            if self.state == "Alarm":
                self.state = "Idle"
            return {"status": "ok", "response": "ok", "is_mock": True}
        if upper in ("$H", "G28"):
            self.mpos = (0.0, 0.0, 5.0)
            self.wpos = self.mpos
            self.state = "Idle"
            return {"status": "ok", "response": "ok", "is_mock": True}

        if self.state == "Alarm":
            return {"status": "error", "response": "error:9 (Alarm lock - send $X to unlock)", "is_mock": True}

        # Parse position updates from mock G0/G1/G2/G3 moves
        if re.match(r"^G0?[0-3]\b", upper):
            x, y, z = self.mpos
            for m in re.finditer(r"([XYZF])(-?\d+(?:\.\d+)?)", upper):
                axis, val_s = m.group(1), m.group(2)
                val = float(val_s)
                if axis == "X":
                    x = val
                elif axis == "Y":
                    y = val
                elif axis == "Z":
                    z = val
                elif axis == "F":
                    self.feed_rate = val
            self.mpos = (round(x, 3), round(y, 3), round(z, 3))
            self.wpos = self.mpos

        return {"status": "ok", "response": "ok", "is_mock": True}


class FluidNCClient:
    """
    Local-Wi-Fi client for interacting with FluidNC on ESP32 over HTTP WebUI or
    raw TCP/Telnet (with 128-byte Grbl character-counting RX buffer streaming),
    plus a built-in Mock controller for safe offline development.
    """

    def __init__(self, settings: FluidNCSettings):
        self.settings = settings
        self.mock_controller = MockFluidNCController()
        self._last_wco: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def parse_grbl_status(self, raw_status: str) -> FluidNCStatus:
        """
        Parses FluidNC/Grbl real-time status frames with arbitrary pipe-delimited fields, e.g.:
        <Run|MPos:15.200,42.800,0.000|FS:1500,0|Pn:P>
        <Home|MPos:1.0,2.0,3.0|WCO:5.0,5.0,0.0|FS:100,0>
        <Door:0|MPos:1.0,2.0,3.0|FS:0,0>
        """
        match = re.search(r"<([^<>|]+)(?:\|([^<>]*))?>", raw_status or "")
        if not match:
            return FluidNCStatus(
                connected=False,
                state="Offline",
                mpos=(0.0, 0.0, 0.0),
                wpos=(0.0, 0.0, 0.0),
                feed_rate=0.0,
                is_mock=False,
                message="Unparseable or empty status response from FluidNC.",
            )

        raw_state = match.group(1).strip()
        base_state = raw_state.split(":", 1)[0]
        if base_state not in _VALID_STATES:
            return FluidNCStatus(
                connected=False,
                state="Offline",
                mpos=(0.0, 0.0, 0.0),
                wpos=(0.0, 0.0, 0.0),
                feed_rate=0.0,
                is_mock=False,
                message=f"Unrecognized FluidNC state frame: {raw_state}",
            )
        state = base_state
        fields_str = match.group(2) or ""

        mpos: Optional[Tuple[float, float, float]] = None
        wpos: Optional[Tuple[float, float, float]] = None
        wco: Optional[Tuple[float, float, float]] = None
        feed = 0.0

        for part in fields_str.split("|"):
            if ":" not in part:
                continue
            key, val = part.split(":", 1)
            nums = [n.strip() for n in val.split(",")]
            try:
                if key == "MPos" and len(nums) >= 3:
                    mpos = (float(nums[0]), float(nums[1]), float(nums[2]))
                elif key == "WPos" and len(nums) >= 3:
                    wpos = (float(nums[0]), float(nums[1]), float(nums[2]))
                elif key == "WCO" and len(nums) >= 3:
                    wco = (float(nums[0]), float(nums[1]), float(nums[2]))
                    self._last_wco = wco
                elif key == "FS" and len(nums) >= 1:
                    feed = float(nums[0])
                elif key == "F" and len(nums) >= 1:
                    feed = float(nums[0])
            except ValueError:
                continue

        eff_wco = wco or self._last_wco
        if mpos is None and wpos is not None:
            mpos = (
                round(wpos[0] + eff_wco[0], 3),
                round(wpos[1] + eff_wco[1], 3),
                round(wpos[2] + eff_wco[2], 3),
            )
        if wpos is None and mpos is not None:
            wpos = (
                round(mpos[0] - eff_wco[0], 3),
                round(mpos[1] - eff_wco[1], 3),
                round(mpos[2] - eff_wco[2], 3),
            )
        final_mpos = mpos or (0.0, 0.0, 0.0)
        final_wpos = wpos or final_mpos

        return FluidNCStatus(
            connected=True,
            state=state,
            mpos=final_mpos,
            wpos=final_wpos,
            feed_rate=feed,
            is_mock=False,
            message=f"Live FluidNC status: {raw_state}",
        )

    async def _telnet_exchange(self, payload: bytes, read_until_ok: bool = True, timeout: float = 4.0) -> str:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.settings.ip_address, self.settings.port),
            timeout=timeout,
        )
        try:
            writer.write(payload)
            await writer.drain()
            chunks: List[str] = []
            deadline = asyncio.get_running_loop().time() + timeout
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                line = await asyncio.wait_for(reader.readline(), timeout=remaining)
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    chunks.append(text)
                if not read_until_ok and text.startswith("<") and text.endswith(">"):
                    break
                if read_until_ok and (text == "ok" or text.startswith(("error:", "ALARM:"))):
                    break
            return "\n".join(chunks)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def get_status(self) -> FluidNCStatus:
        if self.settings.use_mock:
            return self.mock_controller.get_status()

        if self.settings.connection_type == "telnet":
            try:
                raw = await self._telnet_exchange(b"?", read_until_ok=False, timeout=3.0)
                return self.parse_grbl_status(raw)
            except Exception as e:
                logger.warning(f"Telnet status failed ({self.settings.ip_address}:{self.settings.port}): {e}")
                return FluidNCStatus(
                    connected=False,
                    state="Offline",
                    mpos=(0.0, 0.0, 0.0),
                    wpos=(0.0, 0.0, 0.0),
                    feed_rate=0.0,
                    is_mock=False,
                    message=f"Telnet connection failed: {e}",
                )

        target_url = f"http://{self.settings.ip_address}:{self.settings.port}/command"
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(target_url, params={"commandText": "?"})
                if resp.status_code in (400, 404):
                    resp = await client.get(target_url, params={"cmd": "?"})
                if resp.status_code == 200:
                    return self.parse_grbl_status(resp.text)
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
                message=f"Connection failed: {e}",
            )

    async def send_command(self, command: str) -> Dict[str, Any]:
        if self.settings.use_mock:
            return self.mock_controller.execute_command(command)

        clean = command.strip()
        is_estop = clean.upper() == "M112" or command == "\x18"
        wire_cmd = "\x18" if is_estop else clean

        if self.settings.connection_type == "telnet":
            try:
                payload = b"\x18" if is_estop else (wire_cmd + "\n").encode("ascii", errors="ignore")
                raw = await self._telnet_exchange(payload, read_until_ok=not is_estop, timeout=5.0)
                is_err = raw.startswith(("error:", "ALARM:")) and not is_estop
                return {"status": "error" if is_err else "ok", "response": raw, "is_mock": False}
            except Exception as e:
                return {
                    "status": "error",
                    "message": f"Telnet command failed at {self.settings.ip_address}:{self.settings.port}: {e}",
                    "is_mock": False,
                }

        target_url = f"http://{self.settings.ip_address}:{self.settings.port}/command"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                if is_estop:
                    # FluidNC WebUI real-time soft-reset (0x18) bypasses command queue
                    resp = await client.get(target_url, params={"plain": "\x18"})
                    if resp.status_code in (400, 404):
                        resp = await client.get(target_url, params={"commandText": "\x18"})
                else:
                    resp = await client.get(target_url, params={"commandText": wire_cmd})
                    if resp.status_code in (400, 404):
                        resp = await client.get(target_url, params={"cmd": wire_cmd})
                text = resp.text.strip()
                is_err = resp.status_code != 200 or (text.startswith(("error:", "ALARM:")) and not is_estop)
                return {
                    "status": "error" if is_err else "ok",
                    "code": resp.status_code,
                    "response": text,
                    "is_mock": False,
                }
        except Exception as e:
            return {
                "status": "error",
                "message": f"Could not reach FluidNC at {self.settings.ip_address}: {e}",
                "is_mock": False,
            }

    async def stream_gcode_lines(self, lines: List[str]) -> Dict[str, Any]:
        """
        Streams pre-stripped G-code lines cleanly.
        Uses Grbl/FluidNC 128-byte character-counting RX buffer tracking over Telnet TCP
        for stutter-free motion, and ack-checked sequential delivery for HTTP/Mock.
        """
        if not self.settings.use_mock and self.settings.connection_type == "telnet":
            sent_count = 0
            in_flight_lens: List[int] = []
            try:
                reader, writer = await asyncio.wait_for(
                    asyncio.open_connection(self.settings.ip_address, self.settings.port),
                    timeout=5.0,
                )
                try:
                    for line in lines:
                        encoded = (line.strip() + "\n").encode("ascii", errors="ignore")
                        while in_flight_lens and (sum(in_flight_lens) + len(encoded)) > _RX_BUFFER_BYTES:
                            ack = (await asyncio.wait_for(reader.readline(), timeout=15.0)).decode("utf-8", errors="replace").strip()
                            if not ack:
                                continue
                            if ack.startswith(("error:", "ALARM:")):
                                return {"status": "aborted", "lines_sent": sent_count, "error": ack, "is_mock": False}
                            if ack == "ok":
                                in_flight_lens.pop(0)
                        writer.write(encoded)
                        await writer.drain()
                        in_flight_lens.append(len(encoded))
                        sent_count += 1

                    while in_flight_lens:
                        ack = (await asyncio.wait_for(reader.readline(), timeout=30.0)).decode("utf-8", errors="replace").strip()
                        if ack.startswith(("error:", "ALARM:")):
                            return {"status": "aborted", "lines_sent": sent_count, "error": ack, "is_mock": False}
                        if ack == "ok":
                            in_flight_lens.pop(0)
                    return {"status": "completed", "lines_sent": sent_count, "is_mock": False, "transport": "telnet_cc"}
                finally:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except Exception:
                        pass
            except Exception as e:
                return {"status": "aborted", "lines_sent": sent_count, "error": str(e), "is_mock": False}

        sent_count = 0
        for line in lines:
            res = await self.send_command(line)
            if res.get("status") != "ok":
                return {"status": "aborted", "lines_sent": sent_count, "error": res, "is_mock": self.settings.use_mock}
            sent_count += 1
        return {"status": "completed", "lines_sent": sent_count, "is_mock": self.settings.use_mock}
