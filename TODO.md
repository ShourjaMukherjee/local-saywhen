# To do

## Next: reply system (part 2)

A voice agent that answers: speech in, a local LLM, speech out.

- [x] Voice: Pocket TTS runs locally, first audio in under 0.1 s (`docs/leads/tts.md`)
- [ ] Pocket TTS as a separate process: its `sentencepiece` conflicts with `moshi-mlx`
- [x] pi harness runs on llama-server with Qwen3.5 2B and 4B, 4-bit (`docs/leads/pi.md`, `agent/pi/`)
- [x] Own minimal loop (`src/saywhen/agent/`) answers and calls tools on the 2B model
- [ ] Keep one pi process per conversation (RPC), so the agent has memory
- [ ] Limit pi's tools and turns: it has no sandbox and no turn limit
- [x] Chat page joins the parts: voice in, Smart Turn end of turn, agent, spoken answer
- [x] Interruption by Speak or Esc: stops the voice and the answer
- [x] Voice mode: browser microphone and playback (echo cancellation), turns end by Smart Turn, talk over the answer to interrupt
- [ ] Test voice mode on loudspeakers: does the answer interrupt itself?
- [ ] First sound comes about 3 s after the end of speech: speak the first clause sooner
- [ ] An interrupted turn is dropped from the agent's history: keep what was said
- [ ] Pipecat: not used, except its Smart Turn model. Look again if the pipeline grows (more transports, more services)
- [ ] Chat page on pi (RPC) as a second backend
- [ ] Measure memory and delay of all parts together
- [ ] End-of-turn detection, so the agent knows when to answer (Smart Turn, Kyutai pause heads)
- [ ] Interruption: stop the reply when the user speaks
- [ ] Decide: same repo or a second one

## Dictation

- [ ] Try it in apps that block simulated typing, and list the limits in the README
- [x] Kyutai 4-bit and 8-bit measured: same word error rate, 4-bit is fastest (README)
- [ ] Make 4-bit the default
- [ ] Number normalisation in the word error rate (digits against number words)
- [ ] Run Parakeet TDT 0.6B v3 and Moonshine through `scripts/stt_bench.py`
- [ ] Check the start-of-stream failure on more microphones and speakers
- [ ] Run as a menu bar app, not from a terminal
- [ ] Chrome extension, to share it. Two routes: a thin extension that talks to this app on localhost,
      or a model that runs in the browser on WebGPU (Moonshine or Whisper; no Kyutai web build known)

## Turn detection study

- [ ] Silence ablation: is the score only a silence timer? Control for the zero padding in eot-bench
- [ ] Prosody ablations: flat pitch, final-syllable compression, low-pass, against the resynthesis control
- [ ] Per-category and Hindi curves; text-only model (NAMO) on the same clips
- [ ] Context length: 0.5 to 8 s
- [ ] Kyutai pause heads on real speech, not 3 synthetic clips
- [ ] Sweep the Silero timeout baseline on the data
- [ ] Ask LiveKit which licence the eot-bench data has (card says CC-BY 4.0, README says Apache-2.0)
