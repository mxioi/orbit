"""Text-to-speech: Piper (VITS-based), not Kokoro (StyleTTS2-based). Kokoro's
GPU path was a confirmed dead end on this card's Pascal generation (Quadro
P500, no tensor cores) -- "CUBLAS failure 8: the function requires an
architectural feature absent from the device" -- and even on CPU it ran at
~2.3x real-time (too slow for a voice assistant). Piper's simpler
architecture measured RTF 0.09x CPU-only on the exact same hardware and
text -- ~25x faster than Kokoro, no GPU needed at all.
"""
import os
import random
import re
import time

import numpy as np
import sounddevice as sd
from piper import PiperVoice
from piper.config import SynthesisConfig

# Piper's default comma pause reads as too short/ignorable (a property of
# this voice model's training, not exposed as a tunable pause-duration
# param). Fixed by ear, A/B tested live: length_scale=1.2 slows the whole
# utterance ~20% (pauses scale with it too), combined with swapping commas
# for semicolons (a stronger pause point for this phonemizer). Confirmed
# on both a synthetic multi-comma sentence and a natural multi-sentence
# passage -- user's call: "better than being too fast, that's for sure."
PIPER_SYNTHESIS_CONFIG = SynthesisConfig(length_scale=1.2)
PIPER_MODEL = "piper_models/en_US-lessac-medium.onnx"


def load_piper():
    t0 = time.time()
    voice = PiperVoice.load(PIPER_MODEL)
    list(voice.synthesize("warmup."))  # first call pays a one-time cost too
    print(f"Loaded+warmed Piper in {time.time()-t0:.1f}s")
    return voice


def strip_markdown_for_speech(text):
    """Turnstone's responses are formatted for a text chat UI (bold,
    blockquotes, bullets, headers) -- Piper otherwise tries to pronounce
    those symbols literally. Light regex strip, not a full markdown
    parser; good enough for LLM-typical output."""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)  # code blocks
    text = re.sub(r"`([^`]+)`", r"\1", text)  # inline code
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)  # bold
    text = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", text)  # italic
    text = re.sub(r"^\s*>\s?", "", text, flags=re.MULTILINE)  # blockquotes
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)  # headers
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)  # bullet lists
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)  # numbered lists
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # [text](links)

    # Piper's phonemizer (espeak-ng) only splits/pauses on sentence
    # punctuation, not bare newlines -- markdown headers and list items
    # commonly have no terminal punctuation once their marker is stripped,
    # so they run straight into the next line with no pause at all.
    # Confirmed live: a 5-section bulleted breakdown read as one unbroken
    # run-on. Give every non-empty line real terminal punctuation.
    lines = []
    for line in text.split("\n"):
        line = line.strip()
        if line and not re.search(r"[.!?:;,]$", line):
            line += "."
        lines.append(line)
    text = "\n".join(lines)

    text = re.sub(r"[ \t]+", " ", text)

    # Piper's comma pause reads as too short/near-ignorable on this voice
    # (a training-data property, not a tunable param) -- semicolons get a
    # more pronounced pause from the same phonemizer. A/B tested live
    # against length_scale alone and combined; user's call.
    text = text.replace(",", ";")

    return text.strip()


# Cap on how many sentences get spoken (ORBIT_MAX_SENTENCES, 0 = no cap).
# Voice answers that run long lose the listener, and small models sometimes
# don't stop at all -- on the phone version of Orbit a 9B model once kept
# going with "No, I'm just checking. Anyway, is there anything else...?"
# over and over, playing both sides of a conversation. 4 rather than the
# phone's 3, since this client is also used for "explain X" questions.
MAX_SPOKEN_SENTENCES = int(os.environ.get("ORBIT_MAX_SENTENCES", "4"))
_OFFER_RE = re.compile(
    r"\b(anything else|would you like (me|to)|let me know if|do you want me to|feel free to|"
    r"is there something else)\b", re.I)


def shorten_for_speech(text, max_sentences=None):
    """Trim a reply to what's worth hearing. Walks the sentences and stops
    at the first one that (a) offers more help ("Anything else I can help
    with?") -- everything after such an offer was self-talk in every case
    seen -- or (b) repeats an earlier sentence (a model looping on itself).
    Then caps the sentence count. Runs on already-markdown-stripped text.
    Never returns empty for a non-empty reply: if the very first sentence
    is the offer, it's kept."""
    max_sentences = MAX_SPOKEN_SENTENCES if max_sentences is None else max_sentences
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ").strip()) if s]
    kept, seen = [], set()
    for s in sentences:
        key = re.sub(r"\W+", " ", s).strip().lower()
        if kept and (_OFFER_RE.search(s) or key in seen):
            break
        seen.add(key)
        kept.append(s)
    if max_sentences > 0:
        kept = kept[:max_sentences]
    return " ".join(kept).strip()


# Short "what I'm doing" lines spoken while a tool call runs, keyed by tool
# name (the part after "mcp__<server>__"). Same idea as ChatGPT voice mode:
# only when something is actually being checked (chat answers get no
# filler), about the actual check, never the same phrase twice in a row.
# Replaced a fixed "One moment, checking" on the phone version, which got
# annoying fast. Unknown tools fall back to _generic.
FILLERS = {
    "proxmox_inventory": ["Let me see what's running on Proxmox.", "Looking at the virtual machines."],
    "proxmox_storage": ["Checking the Proxmox storage.", "Let me look at the disks on Proxmox."],
    "unraid_storage": ["Let me look at unraid.", "Checking the unraid array."],
    "docker_ps": ["Having a look at the containers.", "Let me check Docker."],
    "uptime_kuma_down": ["Having a look at Uptime Kuma.", "Let me see what's down.", "Checking the monitors."],
    "plex_health": ["Let me check Plex.", "Looking at Plex."],
    "tailscale_status": ["Checking Tailscale.", "Let me look at the tailnet."],
    "duplicati_status": ["Checking the backups.", "Let me look at the backup jobs."],
    "vault_status": ["Checking Vault.", "Let me look at Vault."],
    "vaultwarden_health": ["Checking Vaultwarden."],
    "zammad_open_tickets": ["Let me look at the tickets.", "Checking Zammad."],
    "watchtower_report": ["Let me see what Watchtower updated."],
    "ad_health": ["Checking Active Directory.", "Let me look at the domain controllers."],
    "dns_health": ["Checking DNS."],
    "wiki_search": ["Let me search the wiki.", "Looking that up in the wiki."],
    "wiki_page": ["Reading the wiki page."],
    "web_search": ["Let me look that up.", "Searching for that."],
    "web_fetch": ["Reading that page."],
    "_generic": ["Let me have a look.", "Okay, one sec.", "Let me see."],
}
# Tools too quick or too internal to announce (they'd just add speech
# in front of a fast answer).
_SILENT_TOOLS = {"tool_search", "recall", "memory", "read_file", "search"}


class FillerVoice:
    """Speaks at most one short filler per turn, the first time a tool that
    actually takes a moment gets called. Phrases are synthesized lazily and
    cached, so each one costs synthesis time only once per run. Playback is
    non-blocking (sd.play), like the ack chime; the mic is already ignored
    while THINKING (see assistant_app.mic_loop's callback), so the filler
    can't be heard back as a new utterance."""

    def __init__(self, piper_voice):
        self._voice = piper_voice
        self._cache = {}
        self._last = {}
        self._spoken_this_turn = False

    def new_turn(self):
        self._spoken_this_turn = False

    def on_tool(self, tool_name):
        if self._spoken_this_turn:
            return
        short = tool_name.split("__")[-1]
        if short in _SILENT_TOOLS:
            return
        key = short if short in FILLERS else "_generic"
        options = FILLERS[key]
        last = self._last.get(key, -1)
        idx = random.choice([i for i in range(len(options)) if i != last] or [0])
        self._last[key] = idx
        self._spoken_this_turn = True
        try:
            phrase = options[idx]
            if phrase not in self._cache:
                chunks = list(self._voice.synthesize(phrase, PIPER_SYNTHESIS_CONFIG))
                if not chunks:
                    return
                self._cache[phrase] = (np.concatenate([c.audio_int16_array for c in chunks]),
                                       chunks[0].sample_rate)
            audio, sample_rate = self._cache[phrase]
            sd.play(audio, sample_rate)
        except Exception as e:  # a filler is never worth failing a turn over
            print(f"[tts] filler failed: {e!r}")


def play_ack_chime():
    """Instant audio feedback the moment VAD decides you've stopped talking
    -- fires before STT/LLM latency even starts, so there's *something*
    immediately in response to speaking rather than dead air until a reply
    eventually arrives. Synthesized on the fly (no asset file to ship/load);
    two quick soft ascending tones with a raised-cosine envelope on each to
    avoid audible clicks at the start/end of a tone. sd.play() without a
    following sd.wait() is non-blocking -- the caller (mic_loop) continues
    immediately without waiting for this ~120ms sound to finish."""
    sr = 22050

    def tone(freq, dur):
        n = int(sr * dur)
        t = np.arange(n) / sr
        envelope = np.sin(np.pi * t / dur) ** 2
        return (np.sin(2 * np.pi * freq * t) * envelope).astype(np.float32)

    gap = np.zeros(int(sr * 0.015), dtype=np.float32)
    chime = np.concatenate([tone(660, 0.045), gap, tone(880, 0.06)]) * 0.25
    sd.play(chime, sr)


def speak(piper_voice, text, on_amplitude=None, stop_event=None, on_synthesis_done=None):
    """Synthesize and play text. If on_amplitude is given, it's called
    repeatedly during playback with a 0..1 loudness estimate (for driving
    the avatar's speech-reactive swell) and once more with 0.0 when done.

    If stop_event is given (a threading.Event), playback checks it before
    writing each ~80ms block and cuts immediately via stream.abort() if
    it's set -- for barge-in, where "immediately" matters (stream.stop()
    would instead let whatever's already buffered on the audio device
    finish playing out first, not the instant cutoff barge-in needs).

    on_synthesis_done, if given, fires once piper_voice.synthesize() has
    actually finished and real audio is about to start playing -- NOT
    called at all if there's nothing to speak (empty/whitespace-only
    text), since there's no playback about to start in that case either.
    assistant_app.py uses this to only flip the avatar to its SPEAKING
    state once synthesis (which can take real, sometimes-not-brief time)
    is done, instead of the instant this function is called -- confirmed
    live: without this, the avatar looked like it was already talking
    while still completely silent, for however long synthesis took.

    Returns True if playback completed normally, False if it was stopped
    early via stop_event."""
    # strip first: it gives every line terminal punctuation, which is what
    # shorten_for_speech splits sentences on.
    clean = shorten_for_speech(strip_markdown_for_speech(text))
    chunks = list(piper_voice.synthesize(clean, PIPER_SYNTHESIS_CONFIG))
    if not chunks:
        return True
    audio = np.concatenate([c.audio_int16_array for c in chunks])
    sample_rate = chunks[0].sample_rate
    # Let a still-playing filler (FillerVoice, sd.play) or ack chime finish
    # rather than talking over it. Usually already done by now, since
    # synthesis above takes longer than a one-line filler.
    sd.wait()
    if on_synthesis_done:
        on_synthesis_done()

    if on_amplitude is None and stop_event is None:
        sd.play(audio, sample_rate)
        sd.wait()
        return True

    # Stream in small blocks (~80ms) instead of one sd.play() call so the
    # avatar can react to the audio's actual loudness envelope as it plays
    # (rather than jumping straight to a static "speaking" pose), and so
    # stop_event gets checked often enough for barge-in to feel immediate.
    block = max(1, int(sample_rate * 0.08))
    completed = True
    with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="int16") as stream:
        for i in range(0, len(audio), block):
            if stop_event is not None and stop_event.is_set():
                stream.abort()  # discard whatever's still buffered -- immediate silence
                completed = False
                break
            seg = audio[i:i + block]
            rms = float(np.sqrt(np.mean((seg.astype(np.float32) / 32768.0) ** 2)))
            # Empirical scale, not audibly verified (can't hear it myself) --
            # Piper's typical RMS peaks well under full-scale, so a flat
            # 1:1 mapping read as barely-moving; 4x gave visible swell in
            # the earlier avatar amplitude tests. Retune by ear if it looks
            # under/over-reactive once actually watched during real speech.
            if on_amplitude:
                on_amplitude(min(1.0, rms * 4.0))
            stream.write(seg)
    if on_amplitude:
        on_amplitude(0.0)
    return completed
