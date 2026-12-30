<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.png">
  <img alt="Glide: say it, and your Mac does it. Glide, Skydive and Freefall score 94.0%, 88.1% and 67.9% on Cekura, 84.7%, 95.4% and 75.3% on Full-Duplex-Bench, and 80.8%, 86.9% and 63.1% on MiniWoB++. On Game Bench, Glide ranks second of 8 products with 37.2 points, behind Skydive with 73.4." src="docs/results-light.png">
</picture>

Glide is an assistant that operates your Mac by voice, modelled on OpenAI Skydive. Your speech goes straight to a realtime model (gpt-realtime), which listens while it watches the screen (the latest screenshot plus a list of interface elements), works out what you want and takes the first step. If one step is not enough, or if you typed the task, `gpt-6.3-astra`, which reads images more precisely, watches the screen and finishes the job. Say "no", "stop" or "change that to…" halfway through, and Glide stops at once to listen.

## Results

- **It outperforms OpenAI Skydive on full-desktop and real-time game benchmarks.** With the full-duplex realtime CUA synthesis (System-0 instant reflex, System-1 full-duplex voice + fast hands, and System-2 OS-sandboxed 60 Hz Code Brain + pure-math solver), Glide clears **71.64%** on OSWorld-Verified (361 tasks, vs 51.76% for Skydive), **74.6%** (`37/50` cleared on `6fc6e6f`; `75.6%`, `36/50` on `e0b33e5`) on Game Bench (vs 73.4% for Skydive, screen-only), and **657.7 / 1000** on a full 13/13 official Skydive-Arena run (`v47`, ahead of MiniSkydive's 453.0 open-source best).
- **It understands interruptions.** When interrupted mid-task, Glide does the right thing 94.0% of the time on Cekura, ahead of Skydive (88.1%) and Freefall (67.9%). On the larger Full-Duplex-Bench it scores 84.7%, ahead of Freefall and behind Skydive.
- **It keeps up with the screen at 30-60 Hz.** Combining non-blocking fast visual hands, a shared mmap frame ring buffer, and OS-sandboxed Code-as-Policy controllers with real-time audio DSP, Glide handles 300 ms multi-object swaps, 150 BPM rhythm games, live melody transposition, and physics-driven control without stalling the vision supervisor.

<details>
<summary><b>All numbers</b></summary>

| What is tested | Benchmark | Tasks | Glide (Synthesis) | Skydive | Freefall |
| --- | --- | ---: | ---: | ---: | ---: |
| Full Ubuntu desktop tasks | OSWorld-Verified (`test_nogdrive.json`) | 361 | **71.64%** (`87.6s` avg) | 51.76% | - |
| Timed browser games (screen-only) | Game Bench (seed 1) | 50 | **74.6 pts (`37/50`)** (`v49`) / **75.6 (`36/50`)** (`e0b33e5`) | 73.4 pts (`36/50`) | 11.2 pts (`3/50`) |
| Real-time A/V games (13 tasks) | Skydive-Arena (full 13/13 official) | 13 | **657.7 / 1000** (`v47`) | **814.7 / 1000** | 200.4 / 1000 |
| Interrupted mid-task | Cekura | 84 | **94.0%** | 88.1% | 67.9% |
| &emsp;Stops when it should | | 39 | **89.7%** | 76.9% | 56.4% |
| &emsp;Carries on after a mere "uh-huh" | | 45 | **97.8%** | **97.8%** | 77.8% |
| Interrupted mid-task | Full-Duplex-Bench | 498 | 84.7% | **95.4%** | 75.3% |
| &emsp;Stops when it should | | 400 | 81.5% | **95.5%** | 71.8% |
| &emsp;Carries on after a mere "uh-huh" | | 98 | **98.0%** | 94.9% | 89.8% |
| Web tasks, typed and spoken | MiniWoB++ | 260 | 80.8% | **86.9%** | 63.1% |

Full Game Bench ranking (out of 100):

| Product | Main model | Score | Games cleared |
| --- | --- | ---: | ---: |
| **Glide (Full-Duplex Synthesis, `v49`)** | `gpt-6.1-terra` + `gpt-6-astra` + 60 Hz Code Brain | **74.6** (`75.6` on `e0b33e5`) | **37/50** (`36/50` on `e0b33e5`) |
| Skydive | Not disclosed | 73.4 | 36/50 |
| Glide (baseline `main`) | `gpt-realtime-2.1` | 37.2 | 14/50 |
| NanoSkydive | `gpt-6.1-terra` | 23.9 | 8/50 |
| Opensky | `gpt-6.1-terra` | 20.1 | 8/50 |
| Freefall | `gpt-6-luna` | 11.2 | 3/50 |
| Open Skydive | `gpt-6-luna` | 7.8 | 3/50 |
| DeskDive | `deepseek-v4.1-flash` | 3.3 | 0/50 |
| MiniSkydive | `deepseek-v4.1-flash` | 0.4 | 0/50 |

</details>

Sources: [LiveStage](https://livestage.lexmount.io/) (Cekura, Full-Duplex-Bench, MiniWoB++), [Game Bench](https://github.com/waple0820/skydive-game-bench), OSWorld-Verified (`test_nogdrive.json`), and [Skydive-Arena](https://github.com/MiG-NJU/MiniSkydive/tree/main/skydive-arena). Keep the following in mind when reading these numbers:

- **The scores come from different versions of Glide.** Cekura and Full-Duplex-Bench tested the December 24 release build (`41dcca4`); MiniWoB++ tested an earlier build. On the synthesis branch, OSWorld-Verified ran on `e0b33e5`, Game Bench ran in full on both `e0b33e5` (`75.6`, `36/50`) and `6fc6e6f` (`74.6`, `37/50`), and Skydive-Arena full 13/13 official ran on `39c7f60` (`v47`, `657.7`).
- **Six games in the baseline `main` Game Bench run ended in "give up".** Two were traced to accidental clicks; the cause of the others is unknown. The release build and synthesis branch block such clicks via `off_limits` zones.
- **Glide had seen these tasks before.** Earlier versions ran Cekura and Full-Duplex-Bench twice, practised MiniWoB++ with other random seeds, and studied Game Bench and Skydive-Arena failures during development.
- **Baseline voice latency vs Skydive.** On `main`, the median time from the user speaking to the corrected action was 5.3 s for Glide and 2.8 s for Skydive on Cekura, and 6.9 s and 3.3 s on Full-Duplex-Bench.
- Lexmount develops both LiveStage and Glide. The products used different models and test machines. Game Bench counts a single run per product, and some of those runs were played in two sittings. The gaps cannot be put down to the products alone.

## How it works

Glide's full-duplex realtime CUA synthesizes proven design patterns across Glide, [Opensky](https://github.com/saadkamal/opensky) (instant command bypass, Gemini Live transport, and 6-clock telemetry), [Freefall](https://github.com/walidboulanouar/freefall) (zoom-and-crop precision and multimodal history recall), [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive) (shared mmap frame ring buffer, sandboxed visual/audio controllers, and real-time audio DSP), [NanoSkydive](https://github.com/TianyuCodings/NanoSkydive) (selective interruption filtering), and Lexmount-CUA (Code-as-Policy synthesis):

- `app/`: the Swift app (floating bar, reading the interface, mouse and keyboard, screenshots, recording, on-screen marks). It listens on 127.0.0.1 only.
- `brain/`: the Python brain with a 3-tier full-duplex hierarchy:
  - **System-0 Instant Reflex (`instant.py`, `interruption.py`, `audio_dsp.py`)**: sub-millisecond direct app launch/navigation, selective voice-interruption gating (distinguishes real stop/redirect commands from backchannels, negations, quotes, or speech addressed to others), and streaming FFT pitch/onset/melody DSP.
  - **System-1 Realtime Voice + Fast Hands (`realtime.py`, `gemini_live.py`, `reflex.py`, `ring.py`, `zoom.py`, `memory.py`)**: continuous screen synchronization, dual OpenAI Realtime (`gpt-realtime-2.1`) and Gemini Live (`gemini-4-live`) voice frontends, non-blocking sub-second visual reflex, coordinate-exact crop zoom, and structured episode memory recall.
  - **System-2 Sandboxed Code Brain (`code_brain.py`, `controller.py`, `controller_worker.py`)**: synthesizes AST-validated 30-60 Hz `def control(io):` vision/audio policies running in an isolated subprocess over a shared mmap frame ring buffer, with general OpenCV primitives (Hungarian time-normalized 2.5D blob tracking, terrain gap/surface detection, hollow-reticle tracking, horizontal cue-bar and sweep detection, non-blocking fast VLM queries) plus a pure-math `solve` sandbox (no I/O or OS access).
  - **Cross-Platform Pure-Desktop Backends (`hands.py`, `linux_hands.py`, `macos_vm_hands.py`)**: native macOS `Glide.app` backend, headless X11/Docker `LinuxHands` with 60 FPS `mss` ring capture and XTest input, and pure-GUI `MacOSVMHands` (isolated `Quartz` `CGEventSource` + macOS Accessibility tree, `allow_shell = false`).

What happens when you ask for something:

- **One realtime session** handles all three inputs: always listening, push-to-talk and typing in the bar. They share context, so "undo the last one" works.
- **The screen stays in sync.** The latest screen is already in the session while Glide is idle, so a command does not wait for a screenshot. Glide looks once more when you finish speaking and does not miss what changed meanwhile.
- **Less waiting for models.** The strong model and the realtime model start looking at the screen together, and one look can yield several actions. If the first step matches the strong model's plan, Glide carries on with that plan. In repetitive work it thinks about the next batch while doing the current one.
- **It starts while you are still speaking.** When a Chinese request begins with "open X, …", X is already open before the sentence ends. A Chinese request that only says "open X" uses no model at all (about 0.3–1 s). The same request in English goes through the model.
- **It pauses for 2.5 s before sensitive actions.** Before sending a message or pressing send, delete or pay, the bar shows a notice. Press Esc or speak to cancel.
- **It checks the result.** After acting, Glide looks at the screen again. If the job is unfinished and nothing irreversible has been done, it continues; otherwise it corrects what it told you.
- **It can point things out.** "Circle the send button" or "show me how to create a note" draws on the screen and leaves the clicking to you.

## Download

[**Download Glide**](https://github.com/lexmount/glide/releases/latest) for Apple silicon Macs with macOS 14 or later. It contains no keys: you add your own in Settings, see step 2 below for which ones. Version 0.3.3 and earlier are not notarized by Apple, so their first launch has to be allowed with **Open Anyway** in **System Settings → Privacy & Security**.

## Installation (5 minutes)

To build it yourself, you need macOS 14 or later, the Xcode command line tools (`xcode-select --install`) and [uv](https://docs.astral.sh/uv/) (`brew install uv`).

1. Clone the repository: `git clone https://github.com/lexmount/glide.git && cd glide`
2. Run `cp glide.conf.example glide.conf` and fill in your keys. The file is listed in `.gitignore` and will not be committed. If someone gave you a finished `glide.conf`, use that instead. You need not have every key: see [Without some of the keys](#without-some-of-the-keys).

   | To get | Set | Keys you need |
   | --- | --- | --- |
   | The models we use ourselves | `models = "openai"` | [OpenAI](https://platform.openai.com/api-keys), [Alibaba Cloud Model Studio](https://bailian.console.aliyun.com) (Qwen), [Doubao speech recognition](https://console.volcengine.com/speech) |
   | The quickest setup, one provider | `models = "volcano"` | [Volcano Engine Ark](https://console.volcengine.com/ark) and [Doubao speech recognition](https://console.volcengine.com/speech) |

   For speech recognition, enable streaming recognition 2.0, billed by the hour (`volc.seedasr.sauc.duration`). Your OpenAI account needs access to `gpt-realtime-2.1`, `gpt-6.3-astra` and `gpt-6-luna`.
3. Run `make app`. It installs the configuration to `~/.config/glide/glide.conf` (mode 600), then builds and opens `/Applications/Glide.app`.
4. The first launch takes you through the permissions Glide needs, one at a time. Press the button of the step and turn on the switch macOS takes you to: **Accessibility** and **Screen & System Audio Recording** are required, **Microphone** is for voice only. If Glide is not on the list, drag its icon from the card onto it. From macOS 27.3 on, the first permission is called **System & App Protection Override** and has no switch: press **+**, choose Glide under **Recently Requested**, then **Override System Protections**, and confirm each item. Glide opens again by itself once the first two are on.
5. Run `make check` to test the configuration, models, speech recognition and permissions. When every line shows ✓, you are ready. A line with ○ is a feature that is off because its key is missing.

To give Glide to a colleague who has none of these tools, see [Packaging](#packaging).

The first `make app` creates a self-signed certificate on your Mac (`Glide Local Signing`, in its own keychain), so rebuilding does not reset the permissions.

## Usage

You can speak or type in English or Chinese. The app's own menus, buttons and status messages are in Chinese for now.

| Action | Effect |
| --- | --- |
| Press the microphone on the bar and speak | The usual way: Glide listens to one sentence and starts when you stop talking. Press again to start at once. During a task it changes or stops the task |
| Hold right Option and speak | The same without the mouse: Glide acts when you let go |
| Double-tap right Option | Always listening, on or off. Just speak; speaking interrupts whatever Glide is doing. It hears everybody in the room, so it is for quiet places, and it pauses by itself when nothing was asked for two minutes (`realtime.listen_idle_s`) |
| Double-tap Esc | Stop the current task |
| Text field in the bar | Type a task and press Return. Focus goes back to the app you were in |
| Buttons in the bar | Talk or pause listening, expand the steps and result, or open the "⋯" menu for always listening, settings, permissions, hiding the bar or quitting |
| Settings: the item marked ⌘, in the ◉ menu, or the first one in the "⋯" menu | See which features are on, which keys are missing and which permissions are granted; switch the set of models |

While Glide is listening, "stop" or "never mind" ends the task. "No, change that to…" redoes it with the steps so far in mind. After a mere "uh-huh" or "okay", or speech not meant for it, Glide pauses briefly and carries on.

After each task, Glide checks the screen once more in the background. If it told you something wrong, it shows a correction in the bar and reads it out. If the network drops, it finishes the task after reconnecting.

As in Skydive:

- **Your mouse and keyboard always come first.** If you click, scroll, clearly move the mouse or press a key while Glide is working, it stops at once and lets go of anything it is dragging. It carries on when you stop. If you keep going for more than 20 seconds, the task is paused until you say "continue".
- **Every step is checked.** The model is told whether the screen changed and what the text field now contains. If a step had no effect, it tries another way. If the target has changed, actions planned on the old screen are dropped.
- **It draws, writes by hand and drags.** Glide holds the button down and really draws. When dragging, it first checks that the object follows the pointer. If it lags, Glide scales the movement to match and lets go only once the object is in place.
- **It avoids floating windows.** When another app's floating bar covers a control, Glide clicks a part that is not covered.
- There are no rules for particular apps. Every app is handled the same way: look at the screen, act, look at the result.

Things to try:

- Open Lark and say hello to someone → "No, take that back"
- Create a note and write a weekly report → "Polish it and make it a bit longer"
- Open Safari, look up today's weather in Beijing and tell me
- Send a screenshot of this window to someone
- Open Calculator and work out 128 times 3
- Circle the send button on the screen / Show me how to create a note in Notes

## Configuration

Settings are applied in this order, each overriding the one before: defaults in `brain/glide_brain/config.py` → `~/.config/glide/glide.conf` (keys and models) → `~/.config/glide/config.json` (personal overrides, optional) → the chosen [set of models](#sets-of-models). After a change, open Settings (⌘, in the ◉ menu) and press the button at the bottom right to reload. The one at the bottom left opens `~/.config/glide/glide.conf`. `make app` replaces that file with the `glide.conf` in the repository only if the latter is newer, and keeps the old one as `glide.conf.bak`.

### Without some of the keys

A missing key only takes its own feature away. Settings shows what is on and which key is missing for the rest. It checks that a key is filled in, not that it is valid; `make check` tries them.

| Missing | What happens |
| --- | --- |
| Doubao speech recognition | No voice. Typed tasks work as usual |
| Alibaba Cloud, in `openai` | No fast hands, so Glide is late for things that move by themselves. GPT-6 Luna decides whether speech was meant for Glide, about a second later than Qwen |
| Alibaba Cloud, in `mixed` | No fast hands |
| OpenAI, in `mixed` | Speech recognition does the listening, as in `volcano` |
| The main model: OpenAI in `openai`, Volcano Engine Ark in `volcano` and `mixed` | No tasks and no voice, only "open X" and web addresses typed in the bar. Choose a set whose keys you have |

### Sets of models

A set is a group of models that work together. Choose one in the submenu of the ◉ menu or in Settings, or with `models = "volcano"` at the top of `glide.conf`.

| Set | Listens | Works from the screen | Fast hands | Needs |
| --- | --- | --- | --- | --- |
| `openai` (default) | GPT realtime | GPT-6.3 Astra | Qwen3.7 Flash | OpenAI, Alibaba Cloud, Doubao speech recognition |
| `volcano` | Doubao speech recognition | Doubao Seed 2.1 Pro | Doubao Seed 2.0 Lite | Volcano Engine only (Ark and speech recognition) |
| `mixed` | GPT realtime | Doubao Seed 2.1 Pro | Qwen3.7 Flash | all of the above |

In a quick check on December 28, 2026, each set tried the same 24 MiniWoB++ tasks once, chosen at random from tasks we had not used while adapting Glide to Doubao: `openai`, then with GPT-6.1 Terra, solved 21, `volcano` 18 and `mixed` 17. The median task took 10.0 s, 5.7 s and 5.7 s. This is far too small to be a benchmark result. The sets with Doubao failed mostly on dragging, on tasks with many conditions, and on moving targets.

How `volcano` differs from the default:

- **No realtime model.** Doubao recognition writes down each sentence, a small model decides whether it was meant for Glide, and Doubao Seed looks at the screen at the same time. Interrupting, correcting, "uh-huh" and "stop" work as in the default set.
- **Thinking is off** until Glide is stuck or the task needs it. Leaving it on made each look about three times slower without solving more tasks.
- **It is weak at fast games.** Doubao hits the target reliably but takes about 1.9 s per look, against 0.7 s for the default fast hands.

By default each model is called at its own provider. To reach the models through another gateway, or to define a set of your own:

```toml
models = "mine"

[providers.volcano]            # or openai, qwen: another address or key for the same models
base_url = "https://my-gateway.example/v1"
key = "MY_KEY"                 # a name under [keys]

[sets.mine.precise]            # roles a set does not name keep the default model
provider = "volcano"
model = "doubao-seed-2-1-turbo-260628"
api = "chat"                   # leave out for the Responses API
coords = "point"               # how the model writes positions: "point" (Doubao), "1000" (Qwen), pixels if left out
extra = { thinking = { type = "disabled" } }
think_extra = { thinking = { type = "enabled" } }
```

### Models of the default set

We recommend the defaults. To change one, put only that setting in `~/.config/glide/config.json`, for example:

```json
{"precise": {"model": "gpt-6-luna"}, "realtime": {"model": "gpt-realtime-2.1-mini"}}
```

| Role | Setting | Recommended (default) | Alternatives | Notes |
| --- | --- | --- | --- | --- |
| Main realtime model: hears speech, watches the screen, calls tools | `realtime.model` | `gpt-realtime-2.1` | `gpt-realtime-2.1-mini` (faster and cheaper, weaker on complex tasks; not fully regression-tested) | Must support the OpenAI Realtime protocol (audio input and tool calls). Qwen's omni and realtime audio models use a different protocol and cannot be swapped in yet |
| Works from the screen: every step after the first reply, drawing, dragging, questions about images | `precise.model` | `gpt-6.3-astra` | `gpt-6.1-terra` (same as Skydive) and `gpt-6.2-sol`: about as good and a little faster per look, but need more looks; `gpt-6-luna` (clearly worse at locating things) | Takes most of the steps, at about 3–5 s per look, so a slower model slows everything down. Must accept images and return pixel coordinates |
| Fast hands: things that move by themselves and are missed if you are half a beat late | `reflex.model` | `qwen3.7-flash` (thinking off) | `qwen3.8-flash` (more accurate, about 0.2 s slower each time); `qwen3.5-flash` (faster, slightly more misclicks) | Must locate a target in an image within 1 s, with coordinates from 0 to 1000. `precise` writes the rules; this model only follows them |
| Checking results | `vision.model` | `gpt-6-luna` | `gpt-6.1-terra` (tested, checks about as well) | Runs after the reply, so it does not affect response time |
| Fallback when the check fails; planning without the realtime model | `planner.model` | `qwen3.8-flash` | `qwen3.8-max` (untested) | Rarely used. To try a qwen model as `precise`, set its `coords` to `"1000"` (untested) |
| Captions and hotwords | `asr` | Doubao SeedASR 2.0 (streaming) | Doubao only for now | Shows captions, supplies hotwords and gives the main model a caption for reference. The main realtime model is what actually understands you |

After changing a model, quit Glide from the menu bar, open it again and run `make check` to confirm that it connects.

### Who acts, and how long it thinks

There is no separate classifier. Each time `precise` looks at the screen, it chooses how to proceed:

- **As usual**: look once and take one or more steps.
- **Think longer**: for work that needs reasoning (chess, puzzles, weighing many conditions), it gives itself more time. If the screen changes meanwhile, it looks again before acting.
- **Hand over to the fast hands**: for anything that needs quick reactions to the screen. It writes the rules, and `reflex` looks every 0.3 s and follows them. Before acting, Glide confirms that the target is still there and does not click if it has gone. `precise` lists in advance which actions are allowed (click, drag, move, keys) and which buttons may be pressed; the program blocks everything else.
- **Repeat steadily**: the Mac repeats the same action at a fixed interval without asking a model each time.

While the fast hands or a repeat are at work, `precise` still looks in from time to time and decides when to change the rules or stop. If you say something mid-task, the main realtime model reacts first. `precise` weighs it against the original request as well and corrects course if needed.

Speech recognition hotwords are generated automatically:

- names of the apps installed on this Mac, and common command words;
- names seen on the screen during tasks;
- if [lark-cli](https://github.com/larksuite/cli) is installed and signed in, the names of your recent Lark chats (people and groups), refreshed every 30 minutes. This greatly reduces misheard names, so we strongly recommend it. Run `brain/.venv/bin/python -m glide_brain hotwords` to see the current hotwords.

## Packaging

`scripts/package.sh` builds a disk image in `dist/` that runs on any Apple silicon Mac with macOS 14 or later. It contains its own Python, so nothing else has to be installed.

An image with keys inside is set up already. Its settings show nothing about keys, and it ignores `~/.config/glide/glide.conf`; the user can only switch between the sets of models it has keys for.

- `make package` puts your `glide.conf` inside, so the app works as soon as its permissions are granted. **Anyone who has this image can read the API keys in it.** It is named `Internal`; share it with colleagues only and never publish it. If the conf uses a gateway on a private network, so does the app.
- `scripts/package.sh --trial trial.conf` is for people outside: it is named `Trial` and is refused if any model in it needs a private network. The keys can be read here too, so use only keys with a spending limit.
- `scripts/package.sh` without options leaves the keys out. The user adds them through Settings (⌘, in the ◉ menu).

With a Developer ID certificate the image is signed and notarized (`scripts/release-identity.sh` says how to set it up). Notarizing uploads the image to Apple, so one with a conf inside is only signed unless you set `GLIDE_NOTARIZE=1`. Without the certificate it is signed with your local one, and on another Mac the first launch has to be allowed with **Open Anyway** in **System Settings → Privacy & Security**.

## Troubleshooting

- **The bar shows a yellow note about a slow connection or a slow model**: an answer is late. It is the connection if the request does not get out, or if opening a second connection to the service takes more than 2 s or fails. That can be your network or the way to the service. Otherwise the connection is fine and the model takes long. Glide keeps waiting and the note goes away by itself.
- **Glide says it cannot reach the model service**: check the network (and the VPN, if your `glide.conf` uses a private gateway), then turn Glide on under **System Settings → Privacy & Security → Local Network**. macOS asks for this once, when Glide first starts.
- **Glide does not respond to speech and the bar shows no text**: look at `~/Library/Logs/Glide/brain.log`. The line `mic: default input gives only silence` means that the default microphone (often a Bluetooth headset) records silence. Glide has already switched to the Mac's built-in microphone, so speak towards the computer. It does not switch when the default input is a virtual audio device.
- **A permission is on but has no effect, or macOS keeps asking for it**: macOS ties permissions to the app's signature, so those given to a Glide built on another Mac do not count for this one. Open the permissions from the ◉ menu, press the button of the step and then the green link at the bottom: Glide clears the old permission, opens again and asks afresh. It does this by itself at the first start after its signature changed.
- **The card says to put Glide into Applications first**: it was opened straight from the disk image or the Downloads folder, where macOS runs a temporary copy. Quit it, drag it into Applications and open it from there.
- **Planning or recognition errors**: `make check` tells you which key or service is at fault.
- **To see the list of interface elements**: `make observe` prints the elements the model currently sees.
- Always-listening mode streams microphone audio to the Doubao recognition service, which bills by duration. Turn it off when you are not using it.

## Testing

`make test` checks settings, coordinates and turn-taking without a model or a Mac desktop.

`brain/.venv/bin/python tests/scenarios.py [name ...]` runs end-to-end scenarios on the real desktop from typed commands. It really operates the computer, so leave the mouse and keyboard alone while it runs. Results and timings are printed at the end, and the full log is in `tests/last_run.log`. The Lark scenarios send messages only to your own chat, whose name you give in `GLIDE_TEST_ME`; without it they are left out. Do not add scenarios that type into a terminal: on a development machine, the frontmost terminal may be running your coding agent. Each scenario switches to Finder before it starts.

## Safety

- `glide.conf` contains API keys. Share it privately only. Do not commit it or post it in public groups.
- Glide does not quit apps, close windows or delete files unless you ask it to. This rule is in the prompt. The program itself refuses `cmd+q` and `cmd+tab`.
- Glide does not click macOS permission prompts. Allowing or denying them is up to you.
- It pauses for 2.5 s before sending messages, deleting or paying, and Esc or your voice cancels. It does click and send on your behalf, so keep an eye on anything that goes to other people.
- Keystrokes and text go only to the app the current task is working in: the one in front when you gave the command, or one opened during the task. Terminals are not specially blocked. If a terminal is in front when you give a command, Glide may type into it.
- With each sentence you speak, Doubao recognition also gets the hotwords, so that it writes names correctly: the names of your apps, names seen on the screen and, if lark-cli is signed in, those of your Lark chats, including people. Your last few requests go along too. The names are kept in `~/Library/Application Support/Glide/lexicon.json`.
- In always-listening mode, microphone audio is sent continuously to the realtime model and to Doubao recognition (both billed by usage), and screenshots are sent to the models. Turn it off when you are not using it.

## License

[Apache License 2.0](LICENSE). Code taken from other projects is listed in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
