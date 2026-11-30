"""Entry point: `python -m mio run` and `python -m mio discover`."""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys

import aiohttp

from .amadeus import AmadeusClient, AmadeusError
from .audio_server import ClipStore, start_audio_server
from .config import ConfigError, MioConfig, load_config
from .homeassistant import HomeAssistant, HomeAssistantError
from .satellite import Satellite
from .session import Orchestrator
from .stt import WyomingSTT
from .tts import WyomingTTS

log = logging.getLogger("mio")


async def run(cfg: MioConfig) -> None:
    cfg.validate_for_run()
    async with aiohttp.ClientSession() as http:
        store = ClipStore(cfg.audio_server.clip_ttl_s)
        runner = await start_audio_server(cfg.audio_server, store)
        ha = HomeAssistant(cfg.home_assistant, http)
        amadeus = AmadeusClient(cfg.amadeus, http)
        try:
            await _startup_checks(cfg, ha, amadeus)
            orchestrator = Orchestrator(cfg, WyomingSTT(cfg.stt), WyomingTTS(cfg.tts), amadeus, ha, store)

            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, stop.set)

            tasks = [asyncio.create_task(Satellite(m, cfg.vad, orchestrator).run()) for m in cfg.microphones]
            if not tasks:
                log.warning("No microphones configured. Mio is idle; see mio.md ('Microphones').")
            log.info("Mio is running with %d microphone(s)", len(tasks))
            await stop.wait()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await runner.cleanup()


async def _startup_checks(cfg: MioConfig, ha: HomeAssistant, amadeus: AmadeusClient) -> None:
    log.info("Waiting for Amadeus at %s", cfg.amadeus.base_url)
    await amadeus.wait_ready()
    await amadeus.login()
    if cfg.amadeus.apply_voice_behavior:
        await amadeus.apply_voice_behavior()

    known = {s["entity_id"] for s in await ha.discover_speakers()}
    wanted = set(cfg.speakers.default).union(*(m.speaker for m in cfg.microphones))
    for entity in sorted(wanted - known):
        log.warning("Speaker %s was not found in Home Assistant", entity)


async def discover(cfg: MioConfig) -> None:
    if not cfg.home_assistant.token:
        raise ConfigError("home_assistant.token is empty (set MIO_HA_TOKEN)")
    async with aiohttp.ClientSession() as http:
        speakers = await HomeAssistant(cfg.home_assistant, http).discover_speakers()
    print("Speakers (Home Assistant media_player entities):")
    for s in speakers:
        print(f"  {s['entity_id']:<45} {s['state']:<12} {s['name']}")
    print("\nMicrophones are Wyoming satellites listed under `microphones:` in the config (name + tcp:// URI).")


def cli() -> None:
    parser = argparse.ArgumentParser(prog="mio", description="Voice interface for Amadeus")
    parser.add_argument("command", choices=["run", "discover"])
    parser.add_argument("--config", default=os.environ.get("MIO_CONFIG", "/config/mio.yml"))
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
        logging.basicConfig(
            level=getattr(logging, cfg.log_level.upper(), logging.INFO),
            format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        )
        asyncio.run(run(cfg) if args.command == "run" else discover(cfg))
    except (ConfigError, AmadeusError, HomeAssistantError) as exc:
        print(f"mio: {exc}", file=sys.stderr)
        sys.exit(1)