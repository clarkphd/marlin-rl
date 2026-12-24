"""The link between vehicles, against closed forms, published timings and hand-worked cases."""

from __future__ import annotations

import copy
import json
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from marlin.batched import BatchedLocalisation, make_batched
from marlin.comms import Modem, phorcys
from marlin.comms.log import record_messages, summarise
from marlin.comms.network import FATES
from marlin.config.scenario import build_world, load_scenario

SCENARIOS = Path(__file__).parents[1] / "examples" / "scenarios"
FOUR = SCENARIOS / "four_auv_localisation.json"


def scenario(count: int = 4, reach: str = "all", **modem: Any) -> dict[str, Any]:
    """The four-vehicle scenario with ``count`` vehicles, each with changes to its modem."""
    spec = json.loads(FOUR.read_text())
    vehicles = [p for p in spec["platforms"] if p.get("modem")]
    spec["platforms"] = [p for p in spec["platforms"] if p not in vehicles[count:]]
    for p in vehicles[:count]:
        p["modem"] = (p["modem"] or {}) | modem
    return spec


def vehicles(spec: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for p in spec["platforms"] if p.get("modem")]


def place(env: BatchedLocalisation, x_km: list[float], depth_m: float = 100.0) -> None:
    """Put the vehicles on a line, in every copy."""
    for a, x in zip(env.agents, x_km, strict=True):
        env.position[:, a] = env.nav_position[:, a] = [x * 1e3, 1000.0, depth_m]


# -- one message ---------------------------------------------------------------------


@pytest.mark.parametrize("alphabet", [2, 4, 8])
def test_symbol_errors_match_the_closed_form(alphabet: int) -> None:
    """Proakis and Salehi, eq. 4.5-44: an alternating sum, exact for a small alphabet."""
    bits = int(np.log2(alphabet))
    modem = Modem(
        bandwidth_hz=100.0, bit_rate_bps=100.0, alphabet=alphabet,
        code_symbol_bits=bits, codeword_symbols=1, code_data_bits=bits,
    )  # fmt: skip
    for decibels in (-3.0, 2.0, 6.0):
        g = 10 ** (decibels / 10) * bits
        wrong = sum(
            (-1) ** (n + 1) * comb(alphabet - 1, n) / (n + 1) * np.exp(-n / (n + 1) * g)
            for n in range(1, alphabet)
        )
        assert float(modem.success(decibels, bits)) == pytest.approx(1 - wrong, abs=2e-4)


def test_a_phorcys_packet_arrives_as_often_as_a_simulated_receiver_reads_it() -> None:
    """Every signal of every codeword drawn as complex noise, detected and corrected."""
    modem = phorcys("medusa")
    rng = np.random.default_rng(2)
    for snr_db in (-12.0, -11.0):
        energy = 10 ** (snr_db / 10) * 128  # 128 chips add up in the matched filter
        shape = (1500, 63, 64)
        output = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)
        output[..., 0] += np.sqrt(energy)
        wrong = (np.abs(output).argmax(-1) != 0).sum(-1)
        read = (wrong <= 7).mean()
        assert 0.02 < read < 0.98
        assert float(modem.success(snr_db, 256)) == pytest.approx(read, abs=0.045)


def test_phorcys_packets_last_as_long_as_published() -> None:
    """Popoto PMM4511 user manual, long-payload waveform summary; durations in ms."""
    published = {
        ("stheno", 64): (368, 536, 1040, 2048),
        ("stheno", 128): (704, 1040, 2048, 4064),
        ("euryale", 64): (736, 1072, 2080, 4096),
        ("euryale", 128): (1408, 2080, 4096, 8128),
    }
    for (band, chips), durations in published.items():
        modem = phorcys(band, chips)
        ours = [1e3 * modem.duration_s(8 * size) for size in (16, 32, 64, 128)]
        assert ours == pytest.approx(durations, abs=0.5)
    # Neasham (2022): up to 11.89 s for 32 bytes in the lowest band.
    assert phorcys("medusa").duration_s(256) == pytest.approx(11.89, abs=0.01)


def test_a_modem_that_cannot_exist_is_refused() -> None:
    with pytest.raises(ValueError, match="parity"):
        phorcys("medusa", code_corrects=11)
    with pytest.raises(ValueError, match="power of two"):
        Modem(alphabet=6)
    with pytest.raises(ValueError, match="no frame"):
        phorcys("stheno").duration_s(1025)


def test_security_bits_lengthen_a_packet_and_cost_arrivals() -> None:
    plain, sealed = Modem(), Modem(security_bits=224)  # AES-GCM: 96-bit nonce, 128-bit tag
    assert sealed.duration_s(232) - plain.duration_s(232) == pytest.approx(224 / 200)
    assert sealed.success(-3.0, 232) < plain.success(-3.0, 232)


# -- who can hear and read -----------------------------------------------------------


def test_one_way_modems_and_keys_decide_who_reads_what() -> None:
    spec = scenario(3)
    sender, listener, outsider = vehicles(spec)
    sender["modem"]["receives"] = False
    listener["modem"]["transmits"] = False
    outsider["modem"]["key"] = "another"
    for p in (sender, listener, outsider):
        p["report_interval"], p["report_phase"] = 3, [sender, listener, outsider].index(p)
    env = make_batched(spec, 16, 0)
    fates = np.zeros((3, 3, len(FATES) + 1), dtype=int)
    for _ in range(12):
        place(env, [10.0, 10.5, 11.0])
        env._send()
        env.step(np.zeros((16, 3), dtype=np.int64))
        for r in range(3):
            for s in range(3):
                fates[r, s] += np.bincount(env.fate[:, r, s], minlength=len(FATES) + 1)
    arrived, no_key = 1 + FATES.index("arrived"), 1 + FATES.index("receiver lacks the key")
    assert fates[1, 0, arrived] > 0 and fates[2, 0, no_key] > 0
    assert fates[2, 0, arrived] == 0 and fates[1, 2, arrived] == 0
    assert fates[0, :, 1:].sum() == 0, "a vehicle that only transmits hears nothing"
    assert fates[:, 1, 1:].sum() == 0, "a vehicle that only receives sends nothing"
    env.close()


@pytest.mark.parametrize("batched", [False, True])
def test_two_messages_that_cross_are_both_lost(batched: bool) -> None:
    """Three vehicles at 1.5 km spacing, 1 s apart; a packet lasts longer than that."""
    spec = scenario(3)
    for i, p in enumerate(vehicles(spec)):
        p["report_interval"], p["report_phase"] = 1, 0
        p["placement"] = {"type": "fixed", "position_m": [10_000.0 + 1500.0 * i, 1000.0, 100.0]}
    if batched:
        env = make_batched(spec, 4, 0)
        place(env, [10.0, 11.5, 13.0])
        env._send()
        env._deliver()
        assert not env.inbox.any()
        env.close()
        return
    world = build_world(load_scenario(spec))
    world.reset(seed=0)
    world.step()
    assert world.network is not None
    assert {r.fate for r in world.network.log} <= {
        "receiver was sending", "overlapped another message",
    }  # fmt: skip


def test_a_message_takes_the_time_that_sound_needs() -> None:
    spec = scenario(2)
    for i, p in enumerate(vehicles(spec)):
        p["report_interval"], p["report_phase"] = 2, i
        p["placement"] = {"type": "fixed", "position_m": [10_000.0 + 1500.0 * i, 10_000.0, 100.0]}
    world = build_world(load_scenario(spec))
    world.reset(seed=0)
    world.step()
    assert world.network is not None
    first = world.network.log[0]
    modem = world.platforms[first.sender].modem
    assert modem is not None
    speed = world.ocean.sound_speed_at([10_000.0, 10_000.0, 100.0])
    travel = first.ended_s - first.sent_s - modem.duration_s(232)
    assert travel == pytest.approx(1500.0 / speed, rel=1e-3)


# -- relaying ------------------------------------------------------------------------


def chain(relays: bool, count: int = 4) -> dict[str, Any]:
    """Vehicles that only reach their neighbour, 8 km away."""
    spec = scenario(count)
    for i, p in enumerate(vehicles(spec)):
        p["relays"] = relays
        p["report_interval"], p["report_phase"] = count, i
        p["placement"] = {"type": "fixed", "position_m": [2000.0 + 8000.0 * i, 15_000.0, 100.0]}
        p["modem"] = {
            "frequency_hz": 12_000.0, "bandwidth_hz": 4000.0, "bit_rate_bps": 200.0,
            "source_level_db": 184.0,
        }  # fmt: skip
    return spec


def test_news_crosses_a_chain_only_with_relays() -> None:
    """The far end hears the first vehicle through the two between them."""
    for relays in (False, True):
        env = make_batched(chain(relays), 32, 0)
        x = [2.0, 10.0, 18.0, 26.0]
        for _ in range(8):
            place(env, x)
            env._send()
            assert env.link_success[:, 1, 0].mean() > 0.9 > 0.05 > env.link_success[:, 2, 0].mean()
            env.step(np.zeros((32, 4), dtype=np.int64))
        reached = env.heard[:, 3, 0].mean()
        assert reached == 0.0 if not relays else reached > 0.8
        if relays:
            assert (env.hops[:, 3, 0][env.heard[:, 3, 0]] == 2).all()
        env.close()


def test_both_simulators_pass_on_the_same_news() -> None:
    spec = chain(True)
    world = build_world(load_scenario(spec))
    env = make_batched(spec, 1, 0)
    names = [env._platforms[i].id for i in env.agents]
    world.reset(seed=0)
    # A channel without chance: a neighbour always hears, nobody else does.
    near = np.abs(np.subtract.outer(np.arange(4), np.arange(4))) == 1

    def certain(send: Any) -> Any:
        def wrapped(*args: Any) -> None:
            send(*args)
            env.link_success[:] = near[None]

        return wrapped

    env._send = certain(env._send)  # type: ignore[method-assign]
    env.link_success[:] = near[None]
    assert world.network is not None
    for packet in world.network._in_flight:  # type: ignore[attr-defined]
        i, j = names.index(packet.receiver), names.index(packet.message.sender)
        packet.success_probability = float(near[i, j])
    for _ in range(9):
        world.step()
        env.step(np.zeros((1, 4), dtype=np.int64))
        for packet in world.network._in_flight:  # type: ignore[attr-defined]
            i, j = names.index(packet.receiver), names.index(packet.message.sender)
            packet.success_probability = float(near[i, j])
        for r, reader in enumerate(names):
            theirs = {o: (n.hops, n.payload["time_s"]) for o, n in world.known[reader].items()}
            ours = {
                names[o]: (int(env.hops[0, r, o]), float(env.heard_report[0, r, o, 5]))
                for o in range(4)
                if env.heard[0, r, o]
            }
            assert ours == theirs
    assert world.known[names[3]][names[0]].hops == 2
    env.close()


def test_a_report_is_used_once_however_often_it_arrives() -> None:
    """Three vehicles in reach of each other: every relayed copy is old news."""
    spec = chain(True, 3)
    env = make_batched(spec, 8, 0)
    used: dict[tuple[int, int], list[float]] = {}
    for _ in range(9):
        place(env, [10.0, 11.0, 12.0])
        env._send()
        env.step(np.zeros((8, 3), dtype=np.int64))
        for r, o in np.argwhere(env.news[0]):
            used.setdefault((r, o), []).append(float(env.heard_report[0, r, o, 5]))
    assert used
    assert all(len(set(times)) == len(times) for times in used.values())
    env.close()


# -- the log -------------------------------------------------------------------------


def test_the_log_agrees_with_the_counters() -> None:
    from marlin.baselines import named_policy

    log = record_messages(chain(True), named_policy("greedy"), seed=1, episodes=3)
    rows = log["messages"]
    arrived = sum(r["fate"] == "arrived" for r in rows)
    share = np.array([s["messages_delivered"] for s in log["summaries"]])
    by_episode = [
        np.mean([r["fate"] == "arrived" for r in rows if r["episode"] == e]) for e in range(3)
    ]
    assert by_episode == pytest.approx(share)
    assert 0 < arrived < len(rows)
    assert any(r["passed_on"] for r in rows)
    assert "arrived" in summarise(log)


def test_relaying_does_not_change_a_scenario_without_it() -> None:
    plain = scenario()
    off = copy.deepcopy(plain)
    for p in vehicles(off):
        p["relays"] = False
    a, b = make_batched(plain, 4, 0), make_batched(off, 4, 0)
    for _ in range(5):
        move = np.zeros((4, 4), dtype=np.int64)
        a.step(move), b.step(move)
        assert np.array_equal(a.particles, b.particles)
    a.close(), b.close()
