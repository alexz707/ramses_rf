"""Tests for the Meltem M-WRG strategy.

The payloads are frames from M-WRG-S M units (10E0 model VMD-22RES22).
"""

from datetime import datetime as dt
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from ramses_rf.address import Address
from ramses_rf.commands.core import Command
from ramses_rf.commands.dispatcher import CommandDispatcher
from ramses_rf.const import DevType
from ramses_rf.devices.hvac_ventilators import HvacVentilator
from ramses_rf.enums import Action
from ramses_rf.models import HvacState
from ramses_rf.models.hvac_schemas import _2411_PARAMS_SCHEMA
from ramses_rf.payloads.hvac import (
    HvacFanModePayload,
    HvacFanRatePayload,
    HvacFilterChangePayload,
)
from ramses_rf.protocol.ramses import CODES_BY_DEV_SLUG
from ramses_rf.strategies import (
    IthoStrategy,
    MeltemStrategy,
    OrconStrategy,
    best_hvac_strategy,
    model_hvac_strategy,
)
from ramses_rf.strategies.meltem import (
    decode_22f4,
    is_meltem_model,
    recover_filter_days,
)
from ramses_tx import Packet
from ramses_tx.const import I_, W_, Code
from ramses_tx.typing import DeviceIdT

FAN = "32:150093"
REM = "37:150093"
MODEL = "VMD-22RES22"


# --- selection --------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (MODEL, True),
        (" vmd-22res22", True),
        ("VMD-15RMS86", False),
        (None, False),
    ],
)
def test_is_meltem_model(model: str | None, expected: bool) -> None:
    assert is_meltem_model(model) is expected


@pytest.mark.parametrize("scheme", [None, "orcon", "meltem"])
def test_meltem_model_selects_meltem_strategy(scheme: str | None) -> None:
    assert isinstance(
        best_hvac_strategy(FAN, scheme, model=MODEL), MeltemStrategy
    )


def test_explicit_other_scheme_wins_over_model() -> None:
    assert isinstance(
        best_hvac_strategy(FAN, "itho", model=MODEL), IthoStrategy
    )


def test_scheme_meltem_without_model() -> None:
    assert isinstance(best_hvac_strategy(FAN, "meltem"), MeltemStrategy)


def test_model_strategy_only_for_decisive_models() -> None:
    assert model_hvac_strategy("VMD-15RMS86") is None
    assert model_hvac_strategy(None) is None


def test_configured_strategy_from_model_without_scheme() -> None:
    """No _scheme: the 10E0 model alone selects Meltem (others stay None)."""
    gateway = MagicMock()
    fan = HvacVentilator(gateway, Address(cast(DeviceIdT, FAN)))
    assert isinstance(fan.get_configured_strategy(model=MODEL), MeltemStrategy)
    assert fan.get_configured_strategy(model="VMD-15RMS86") is None


# --- 22F4 -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "fan_mode", "fan_rate"),
    [
        ("00200000000000000000200000", "off", "off"),
        ("0060E400000000000000200000", "low", "low"),
        ("0060E500000000000000200000", "medium", "medium"),
        ("0060E600000000000000200000", "high", "high"),
        ("000000000060E3000000200000", "boost", "boost"),
        ("0060CC00000000000000200000", "manual", "40 m³/h"),
        ("0080CDC9000000000000200000", "supply_only", "50/10 m³/h"),
        ("0080C9CD000000000000200000", "extract_only", "10/50 m³/h"),
        ("00800000000000000000200000", "manual", "0/0 m³/h"),  # fans stopped
        ("00600000000000000000200000", "manual", "0 m³/h"),  # echo of 0/0
    ],
)
def test_decode_22f4(payload: str, fan_mode: str, fan_rate: str) -> None:
    assert decode_22f4(bytes.fromhex(payload)) == (fan_mode, fan_rate)


@pytest.mark.parametrize(
    "payload",
    [
        "0060",  # too short
        "0060AA00000000000000200000",  # unknown level code
        "00E0E400000000000000200000",  # unknown mode 7
    ],
)
def test_decode_22f4_unknown_layouts(payload: str) -> None:
    assert decode_22f4(bytes.fromhex(payload)) is None


def _quirk(
    code: Code, payload: dict[str, object], state: HvacState | None = None
) -> dict[str, object]:
    return dict(
        MeltemStrategy().apply_quirk(dict(payload), state or HvacState(), code)
    )


def test_22f4_quirk_replaces_orcon_names() -> None:
    parsed = HvacFanRatePayload.from_bytes(
        bytes.fromhex("00200000000000000000200000")
    ).to_dict()
    assert parsed["fan_mode"] == "paused"  # generic decode

    result = _quirk(Code._22F4, parsed)

    assert result["fan_mode"] == "off"
    assert result["fan_rate"] == "off"


def test_22f4_quirk_leaves_unknown_layout() -> None:
    parsed = HvacFanRatePayload.from_bytes(bytes.fromhex("0040E6")).to_dict()
    assert _quirk(Code._22F4, parsed)["fan_mode"] == parsed["fan_mode"]


def test_22f4_parser_passes_raw_block() -> None:
    parsed = HvacFanRatePayload.from_bytes(
        bytes.fromhex("0060E400000000000000200000")
    ).to_dict()
    assert parsed["_raw_payload"] == "0060E400000000000000200000"


# --- 22F1 -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "fan_mode"),
    [
        ("000006", "low"),
        ("000106", "medium"),
        ("000206", "high"),
        ("000406", "boost"),
    ],
)
def test_22f1_mode_frame_uses_meltem_names(
    payload: str, fan_mode: str
) -> None:
    parsed = HvacFanModePayload.from_bytes(bytes.fromhex(payload)).to_dict()
    result = _quirk(Code._22F1, parsed)
    # the ingestion remap uses the strategy's fan_modes for the index
    assert MeltemStrategy().fan_modes[str(result["_mode_index"])] == fan_mode


@pytest.mark.parametrize("payload", ["0011A9", "0031A9", "0002A9", "0009A9"])
def test_22f1_status_frame_carries_no_mode(payload: str) -> None:
    parsed = HvacFanModePayload.from_bytes(bytes.fromhex(payload)).to_dict()
    result = _quirk(Code._22F1, parsed)
    assert "fan_mode" not in result
    assert "_mode_index" not in result


# --- 31DA -------------------------------------------------------------------


def test_31da_off_replaces_previous_fan_info() -> None:
    state = HvacState(fan_info="speed 1, low")
    assert _quirk(Code._31DA, {"fan_info": "off"}, state)["fan_info"] == "off"


def test_31da_off_kept_by_orcon() -> None:
    """Other vendors keep treating "off" as a placeholder."""
    state = HvacState(fan_info="speed 1, low")
    result = OrconStrategy().apply_quirk(
        {"fan_info": "off"}, state, Code._31DA
    )
    assert result["fan_info"] == "speed 1, low"


# --- 10D0 -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "remaining", "lifetime"),
    [
        ("00FEFEC86F6F", 367, 367),  # right after a filter reset
        ("00FEFEC56A6F", 362, 367),
        ("00FEFEC3676F", 359, 367),
        ("00FEFEC4686F", 360, 367),
    ],
)
def test_10d0_filter_days(payload: str, remaining: int, lifetime: int) -> None:
    parsed = HvacFilterChangePayload.from_bytes(
        bytes.fromhex(payload)
    ).to_dict()
    assert "days_remaining" not in parsed  # bytes 1-2 are N/A

    result = _quirk(Code._10D0, parsed)

    assert result["days_remaining"] == remaining
    assert result["days_lifetime"] == lifetime


def test_10d0_standard_layout_has_no_low_bytes() -> None:
    parsed = HvacFilterChangePayload.from_bytes(
        bytes.fromhex("00B4B4C80000")
    ).to_dict()
    assert "_days_remaining_lsb" not in parsed
    assert parsed["days_remaining"] == 0xB4


def test_recover_filter_days_low_values() -> None:
    assert recover_filter_days(30, 180, 30 / 180) == (30, 180)


# --- 2411 parameters ---------------------------------------------------------


def test_meltem_parameter_set() -> None:
    params = MeltemStrategy().fan_params
    assert params["0D"].description == "LOW (level I) airflow (m³/h)"
    assert (params["0D"].min_value, params["0D"].max_value) == (0, 100)
    assert "3E" not in params  # Orcon ID without a reply on Meltem units
    assert "5D" not in params  # factory reset


def test_default_parameter_set_is_generic() -> None:
    assert OrconStrategy().fan_params == _2411_PARAMS_SCHEMA
    assert OrconStrategy().protected_params == frozenset()


def test_factory_reset_is_protected() -> None:
    assert "5D" in MeltemStrategy().protected_params


def _gateway() -> MagicMock:
    gateway = MagicMock()
    gateway.conversation_manager = None
    gateway.device_registry.device_by_id = {}
    gateway._async_send_dto = AsyncMock(
        return_value=Packet.from_port(
            dt.now(), f"000 RP --- {FAN} {REM} --:------ 2411 004 00000000"
        )
    )
    return gateway


def _meltem_fan(gateway: MagicMock) -> HvacVentilator:
    fan = HvacVentilator(gateway, Address(cast(DeviceIdT, FAN)))
    fan.set_strategy(MeltemStrategy())
    gateway.device_registry.device_by_id[FAN] = fan
    return fan


def _intent(param_id: str, value: float) -> Command:
    return Command(
        src=Address(cast(DeviceIdT, REM)),
        dst=Address(cast(DeviceIdT, FAN)),
        action=Action.SET_FAN_PARAM,
        data={"param_id": param_id, "value": value},
    )


async def test_set_meltem_param_without_reported_definition() -> None:
    """0D isn't in the generic set: the Meltem set encodes the write."""
    gateway = _gateway()
    _meltem_fan(gateway)

    await CommandDispatcher(gateway).send(_intent("0D", 20))

    payload = str(gateway._async_send_dto.call_args.args[0].payload)
    assert payload.startswith("00000D")


async def test_factory_reset_write_is_refused() -> None:
    gateway = _gateway()
    _meltem_fan(gateway)

    with pytest.raises(ValueError, match="must not be written"):
        await CommandDispatcher(gateway).send(_intent("5D", 1))
    gateway._async_send_dto.assert_not_called()


# --- code table and commands ------------------------------------------------


def test_code_table_allows_meltem_frames() -> None:
    assert I_ in CODES_BY_DEV_SLUG[DevType.FAN][Code._22F1]
    assert W_ in CODES_BY_DEV_SLUG[DevType.REM][Code._22F4]


def test_builtin_commands_are_w_22f4_modes() -> None:
    commands = MeltemStrategy().builtin_commands
    assert commands["extract_only"] == {
        "verb": "W",
        "code": Code._22F4,
        "payload": "0080C9CD000000000000200000",
        "type": "mode",
    }
    assert all(c["type"] == "mode" for c in commands.values())  # no 22F3


def test_no_22f3_boost_and_no_unbind() -> None:
    strategy = MeltemStrategy()
    assert strategy.boost_command_name(Code._22F3, "00120F03040404") is None
    with pytest.raises(ValueError):
        strategy.ventilation_demand_payload(0.5)


async def test_unbind_not_verified() -> None:
    assert await MeltemStrategy().unbind_remote(MagicMock(), REM) is False


# --- end to end: both HVAC state update paths ---------------------------------


def _msg(code: Code) -> MagicMock:
    msg = MagicMock()
    msg.code = code
    msg.verb = I_
    msg.src = Address(cast(DeviceIdT, FAN))
    msg.dtm = None
    msg.timestamp = None
    return msg


def _target() -> HvacVentilator:
    fan = HvacVentilator.__new__(HvacVentilator)
    fan.hvac_state = HvacState(fan_info="speed 1, low", fan_mode="manual")
    fan._supports_10d0 = None
    fan._strategy = MeltemStrategy()
    fan._scheme = None
    fan.id = cast(DeviceIdT, FAN)
    return fan


@pytest.mark.parametrize("path", ["projector", "state_projector"])
def test_meltem_status_reaches_hvac_state(path: str) -> None:
    """Off (22F4), the A9 status frame (22F1), off (31DA) and filter days."""
    from ramses_rf.pipeline.ingestion import StateProjector
    from ramses_rf.state_projector import _update_hvac_state

    fan = _target()

    def update(code: Code, payload: dict[str, object]) -> None:
        if path == "projector":
            StateProjector(MagicMock(), MagicMock())._update_hvac_state(
                fan, payload, _msg(code)
            )
        else:
            _update_hvac_state(fan, payload, _msg(code))

    off = HvacFanRatePayload.from_bytes(
        bytes.fromhex("00200000000000000000200000")
    )
    update(Code._22F4, off.to_dict())
    update(
        Code._22F1,
        HvacFanModePayload.from_bytes(bytes.fromhex("0000A9")).to_dict(),
    )
    update(Code._31DA, {"fan_info": "off"})
    update(
        Code._10D0,
        HvacFilterChangePayload.from_bytes(
            bytes.fromhex("00FEFEC3676F")
        ).to_dict(),
    )

    assert fan.hvac_state.fan_mode == "off"
    assert fan.hvac_state.fan_info == "off"
    assert fan.hvac_state.filter_remaining_days == 359
