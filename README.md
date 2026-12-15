# uzu (`m4-coder-rs` Fork)

A high-performance inference engine for AI models, enhanced in this fork for concurrent dual-model local coding workflows on Apple Silicon (Metal GPU + Apple Neural Engine).

[![Qwen4 35B A3B output speed, input speed and memory on Apple M5 Max](docs/images/benchmarks/qwen4-35b-a3b-m5-max.png)](https://trymirai.com/models/trymirai-qwen4-35b-a3b-m?device=macos-m5-max)

<details>
<summary>Apple M4 Max</summary>

[![Qwen4 35B A3B output speed, input speed and memory on Apple M4 Max](docs/images/benchmarks/qwen4-35b-a3b-m4-max.png)](https://trymirai.com/models/trymirai-qwen4-35b-a3b-m?device=macos-m4-max)

</details>

For more upstream benchmark details, see [trymirai.com/metrics](https://trymirai.com/metrics).

## Fork Enhancements (`m4-coder-rs`)

This fork extends `uzu` to run a primary coding model and a background sidecar model simultaneously across Apple Silicon's GPU and Neural Engine, tailored for agentic coding setups (such as Hermes Agent):

- **Apple Neural Engine (ANE) Prefill Coprocessor (`--features ane`, `--enable-ane-lfm3`):** Offloads LFM3-1.7B batched prompt prefill (32+ tokens) to the ANE using FP16 IOSurface weights (24 layers, ~2.8 GiB, 15 compiled Orion buckets), keeping the Metal GPU idle (`< 0.14 W`) during large sidecar prefills.
- **Exact ANE → Metal State Handoff:** Exports raw projected `[K, V]` rows (compacted from QKVG) and chronological gated short-convolution states directly into Metal's sparse quantized KV cache and conv buffers for `B=1` decode. Verified at **16/16 exact greedy decode token parity** and **0.999793 prefill-logit cosine** against pure Metal on real weights.
- **Concurrent Dual-Model Serving (`--sidecar-model`):** Serves a primary model (e.g., Qwen4-35B-A3B NVFP4) alongside a dedicated sidecar route (`lfm3-sidecar`) on independent HTTP model lanes. Primary and sidecar requests execute in parallel across GPU and ANE without blocking on a shared priority arbiter, while same-model requests remain serialized per session and background tasks retain priority-aware scheduling.
- **DFlash 2 Speculative Decoding (`--drafter-model`):** Supports speculative drafting on Metal GPU for Qwen4-35B-A3B (averaging >2 tokens/pass in live server runs).
- **Local Ollama Manifest Loading & Prefix Caching:** Loads local Ollama model manifests directly (`nvfp4`, `mxfp8`, and drafter checkpoints) with server-side prefix caching enabled.
- **Sampling Stability Fixes:** Clamped Metal Gumbel RNG (`rng.h`) to strictly open `(0, 1)` to prevent Token ID `0` collapse, and resolved omitted OpenAI `/v1/chat/completions` sampling fields to safe defaults (`temperature: 0.7`, `top_p: 0.95`) while preserving explicit parameters and `temperature: 0.0` greedy decoding.

### Observed M4 Pro Concurrent Overlap (GPU + ANE)

Measured on an Apple M4 Pro (48 GB unified RAM, 20-core GPU) running `qwen4/35b-a3b-nvfp4` + DFlash 2 (256-token decode) and `lfm3/1.7b-mxfp8` (2,655-token prefill + 128-token decode) via `/v1/chat/completions`:

| Metric | Serialized | Concurrent (GPU + ANE) | Improvement |
|---|---|---|---|
| **Total wall time (both jobs)** | `19.51 s` | **`14.61 s`** | **-4.90 s (-25%)** |
| **LFM3 standalone ANE prefill** | — | `323.5 tok/s` (`522–909 mW` ANE, `< 140 mW` GPU) | GPU kept free |
| **Simultaneous GPU + ANE overlap** | `0 ms` | **~11,700 ms** (`2.6–9.1 W` GPU + `163–573 mW` ANE) | True hardware overlap |

## Mirai Quantization

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-M"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-M" src="docs/images/benchmarks/qwen3.8-27b-m-kl-vs-size.png" width="70%"></a>
</p>

<details>
<summary>Mirai-L and Mirai-S</summary>

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-L"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-L" src="docs/images/benchmarks/qwen3.8-27b-l-kl-vs-size.png" width="70%"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/trymirai/Qwen3.8-27B-S"><img alt="KL divergence versus checkpoint size for Qwen3.8 27B Mirai-S" src="docs/images/benchmarks/qwen3.8-27b-s-kl-vs-size.png" width="70%"></a>
</p>

</details>

We designed our quantization format with the goal of maximising decode performance, and we deliberately traded off rate/distortion profile for hardware friendliness. Read how it works in the [blog post](https://trymirai.com/blog/quantization), and find every Mirai checkpoint in our [Hugging Face collections](https://huggingface.co/trymirai/collections). Checkpoints are exported to the uzu format with [lalamo](https://github.com/trymirai/lalamo).

## Installation

Install the upstream Mirai app together with `mirai`, the uzu command line tool, using [Homebrew](https://formulae.brew.sh/cask/mirai#default). It needs an Apple Silicon Mac with macOS 27 Golden Gate or newer:

```bash
brew install --cask mirai
```

To use this fork's ANE offload, dual-model concurrency, and speculative decoding enhancements, build the CLI from source with `--features ane` (see [Development](#development)).

Run `mirai` to browse, download, and chat with models. Preselect a model with `--model`, passing its identifier or repository id:

```bash
mirai --model trymirai/Qwen4-35B-A3B-M
```

If the model is not downloaded yet, `mirai` starts downloading it automatically.

<details>
<summary><b>Server</b></summary>
<blockquote>

`mirai server` (or the locally built `cli server` binary) runs an OpenAI-compatible HTTP server:

```bash
mirai server --model trymirai/Qwen3.8-27B-M
```

The model is loaded on startup (and downloaded first if needed). By default the server listens on `127.0.0.1:8000`; override the address with `--host` and `--port`:

```bash
mirai server --model trymirai/Qwen3.8-27B-M --host 0.0.0.0 --port 9090
```

### Dual-Model, Speculative Decoding & ANE Offload

Run a primary coding model with a speculative drafter alongside an ANE-offloaded sidecar model on the same endpoint:

```bash
./target/release/cli server \
  --model /Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-nvfp4 \
  --drafter-model /Users/Shared/ollama/manifests/registry.ollama.ai/library/qwen4/35b-a3b-dflash2-nvfp4 \
  --sidecar-model /Users/Shared/ollama/manifests/registry.ollama.ai/library/lfm3/1.7b-mxfp8 \
  --enable-ane-lfm3 \
  --host 127.0.0.1 \
  --port 8000
```

- `--drafter-model` — attaches a speculative drafter (such as DFlash 2) to accelerate primary decode.
- `--sidecar-model` — loads a second model exposed under the `lfm3-sidecar` alias on an independent concurrent request lane.
- `--enable-ane-lfm3` — routes fresh LFM3 sidecar prefills (`>= 32` tokens) through the Apple Neural Engine and hands off KV/convolution state to Metal for decode (requires building with `--features ane`).
- `--sidecar-routing static|auto` (env `UZU_SIDECAR_ROUTING`, default `static`) — with `--enable-ane-lfm3` and a separate sidecar model, `auto` prefills the sidecar on the ANE only while a coder request is active and on Metal otherwise.
- `--prompt-lookup[=BOOL]` (env `UZU_PROMPT_LOOKUP`, default off) — copy-from-context drafting; only has an effect together with `--drafter-model`. Output-identical to lookup-off by design (same exact trie verify path as DFlash); hardware confirmation by gate7 pending.
- `--strict-openai-params` (default off) — answer HTTP 400 for `n != 1` and for a malformed `stop` (not a string or an array of at most 4 strings). `stop` itself is implemented server-side; without this flag `n > 1` is ignored with a one-time warning and a malformed `stop` is ignored.
- `--api-key <KEY>` / `M4_CODER_API_KEY`, `--max-body-mb <N>` (default 64), `--max-queued-requests <N>` (default unlimited) — see [`docs/m4-coder/README.md`](./docs/m4-coder/README.md#server-hardening-flags-opt-in) for details.

For the checked-in M4 Pro setup, build the release CLI and run [`scripts/run-m4-coder-server.sh`](./scripts/run-m4-coder-server.sh). The launcher checks `iogpu.wired_limit_mb`, prints the exact `sudo sysctl iogpu.wired_limit_mb=43008` command when it is `0`, and starts Qwen4 + DFlash2 + LFM3 on `127.0.0.1:8000`. Unless `M4_CODER_LOSSLESS_SPEEDUPS=0` is set, it also passes `--prompt-lookup --sidecar-routing auto` (prompt lookup is output-identical by design, hardware confirmation by gate7 pending; `--sidecar-routing auto` runs the same LFM3 model on Metal or the ANE depending on load, and ANE/Metal numerics differ slightly, so sidecar text can vary run to run; the code defaults stay off). `M4_CODER_DRY_RUN=1` prints the assembled command instead of running it, and any extra arguments are forwarded to `cli server`:

```bash
M4_CODER_DRY_RUN=1 ./scripts/run-m4-coder-server.sh --max-queued-requests 4
M4_CODER_LOSSLESS_SPEEDUPS=0 ./scripts/run-m4-coder-server.sh
```

Hermes Agent users can use [`docs/m4-coder/hermes-config.yaml`](./docs/m4-coder/hermes-config.yaml): it points the primary OpenAI-compatible provider at the local server, routes compression/web/triage to `lfm3-sidecar`, enables compression at `0.50`, and records the Qwen4 non-thinking `presence_penalty: 1.5` preset.

Benchmark commands and report conventions are documented in [`scripts/benchmarks/README.md`](./scripts/benchmarks/README.md). Run benchmark sessions on AC power and retain the exact model manifest paths and generated reports.

It exposes the following endpoints, available both at the root and under `/v1`:

- `POST /v1/chat/completions` — chat completions, with streaming when `"stream": true`. Honors `temperature`, `top_p`, `top_k`, `max_tokens`, `stop` (a string or up to 4 strings, matched on the assistant's content text) and `seed` (omitted `temperature`/`top_p` resolve to `0.7` / `0.95`; `temperature: 0.0` runs greedy decoding). Requests without a `seed` use the one passed with `--seed`, or a random one.
- `GET /v1/models` — lists the loaded primary and sidecar models.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "lfm3-sidecar",
        "messages": [{"role": "user", "content": "Hello!"}],
        "stream": true
    }'
```

To send images to a model that accepts them, use an array for the user message’s `content`. Include one `{"type":"image_url","image_url":{"url":"..."}}` part per image, with the image as a base64 data URL (`data:image/jpeg;base64,...`), followed by a `{"type":"text","text":"What changed between these photos?"}` part.

### Decision models

When `--model` is a decision model, the server serves the [TypeSafe System One API](https://api.typesafe.ai/redoc) instead of chat completions:

```bash
mirai server --model trymirai/d3-flash-M
```

It exposes the following endpoints, available both at the root and under `/v1`:

- `POST /v1/systemone` (or `/v1/decisions`) — answers questions about a `state` text in one request.
- `GET /v1/models` — lists the loaded model.

The request body has a `state` string and a `questions` object that maps your question names to questions. Each question has a `type`, optional `instructions`, and `criteria`:

- `choice` — picks one option. `criteria` maps 1 to 255 option names to their descriptions (or `null`). The answer has the chosen name, a probability for each name, and a confidence.
- `noul` — yes or no. `criteria` is optional and may describe the answers as `{"false": "...", "true": "..."}`. The answer `noul` is the probability of yes.
- `score` — rates on a scale. `criteria` lists 2 to 10 distinct levels from lowest to highest. The answer `score` is the expected level index, with a probability for each level index and a `legend` mapping indices to levels.

```bash
curl [http://127.0.0.1:8000/v1/systemone](http://127.0.0.1:8000/v1/systemone) \
    -H "Content-Type: application/json" \
    -d '{
        "state": "The headphones arrived a day early and sound amazing. The battery lasts all week, and I have already recommended them to two friends.",
        "questions": {
            "topic": {
                "type": "choice",
                "instructions": "What is this message about?",
                "criteria": {
                    "praise": "Compliments about a product or service",
                    "question": "Asks for information or help",
                    "complaint": "Reports a problem"
                }
            },
            "recommend": {
                "type": "noul",
                "instructions": "Would the customer recommend the product?"
            },
            "satisfaction": {
                "type": "score",
                "instructions": "How satisfied is the customer?",
                "criteria": ["Unhappy", "Neutral", "Happy", "Delighted"]
            }
        }
    }'
```

The response answers each question under its name (probabilities rounded here):

```json
{
    "model": "vllm-sr:d3-flash:9b:mirai:mirai-m:4",
    "answers": {
        "topic": {
            "type": "choice",
            "choice": "praise",
            "probabilities": {"praise": 0.9995, "question": 0.0001, "complaint": 0.0004},
            "confidence": 0.9957
        },
        "recommend": {
            "type": "noul",
            "noul": 0.9987
        },
        "satisfaction": {
            "type": "score",
            "score": 2.8875,
            "probabilities": {"0": 0.0005, "1": 0.0015, "2": 0.1080, "3": 0.8900},
            "confidence": 0.7420,
            "legend": {"0": "Unhappy", "1": "Neutral", "2": "Happy", "3": "Delighted"}
        }
    },
    "usage": {"input_tokens": 374, "output_tokens": 0}
}
```

Compared to the TypeSafe API, the server is text only: `state`, `instructions`, and criteria are strings, and there are no `assets` or `box` questions. `model` is optional and ignored, since the loaded model answers. Errors use the same OpenAI-style body as chat completions: an invalid question is rejected with status 400 and names it, for example `"param": "questions.satisfaction"`.

</blockquote>
</details>

## SDK


<details>
<summary>Rust</summary>
<br>

Add the dependency:

```toml
[dependencies]
uzu = { git = "[https://github.com/trymirai/uzu](https://github.com/trymirai/uzu)", branch = "main", package = "uzu" }
```

Run the code below:

```rust
use std::io::{self, Write};

use uzu::{
    engine::{Engine, EngineConfig},
    types::session::chat::{ChatConfig, ChatMessage, ChatReplyConfig},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine_config = EngineConfig::default();
    let engine = Engine::new(engine_config).await?;

    let model = engine.model("trymirai/Qwen3.5-0.8B-M".to_string()).await?.ok_or("Model not found")?;
    let downloader = engine.download(&model).await?;
    while let Some(update) = downloader.next().await {
        print!("\r\u{001B}[2KDownload progress: {:.2}%", update.progress() * 100.0);
        io::stdout().flush()?;
    }
    println!();

    let session = engine.chat(model, ChatConfig::default()).await?;

    let messages = vec![
        ChatMessage::system().with_text("You are a helpful assistant".to_string()),
        ChatMessage::user().with_text("Tell me a short, funny story about a robot".to_string()),
    ];

    let replies = session.reply(messages, ChatReplyConfig::default()).await?;
    if let Some(reply) = replies.last() {
        println!("Reasoning: {}", reply.message.reasoning().unwrap_or_default());
        println!("Text: {}", reply.message.text().unwrap_or_default());
    }

    Ok(())
}
```

</details>

<details>
<summary>Python</summary>
<br>

Add the dependency:

```bash
uv add uzu==0.7.14
```

Run the code below:

```python
import asyncio

from uzu import ChatConfig, ChatMessage, ChatReplyConfig, Engine, EngineConfig


async def main() -> None:
    engine_config = EngineConfig.create()
    engine = await Engine.create(engine_config)

    model = await engine.model("trymirai/Qwen3.5-0.8B-M")
    if model is None:
        return

    async for update in (await engine.download(model)).iterator():
        print(f"\rDownload progress: {update.progress:.2%}", end="", flush=True)
    print()

    session = await engine.chat(model, ChatConfig.create())

    messages = [
        ChatMessage.system().with_text("You are a helpful assistant"),
        ChatMessage.user().with_text("Tell me a short, funny story about a robot"),
    ]

    replies = await session.reply(messages, ChatReplyConfig.create())
    if not replies:
        return

    message = replies[-1].message
    print(f"Reasoning: {message.reasoning}")
    print(f"Text: {message.text}")


if __name__ == "__main__":
    asyncio.run(main())
```

</details>

<details>
<summary>Swift</summary>
<br>

Add the dependency:

```swift
dependencies: [
    .package(url: "[https://github.com/trymirai/uzu.git](https://github.com/trymirai/uzu.git)", from: "0.7.14")
]
```

Run the code below:

```swift
import Foundation
import Uzu

public func runQuickStart() async throws {
    let engineConfig = EngineConfig.create()
    let engine = try await Engine.create(config: engineConfig)
    
    guard let model = try await engine.model(identifier: "trymirai/Qwen3.5-0.8B-M") else {
        return
    }
    
    for try await update in try await engine.download(model: model).iterator() {
        print(String(format: "\r\u{001B}[2KDownload progress: %.2f%%", update.progress() * 100), terminator: "")
        fflush(stdout)
    }
    print()
    
    let session = try await engine.chat(model: model, config: .create())
    
    let messages = [
        ChatMessage.system().withText(text: "You are a helpful assistant"),
        ChatMessage.user().withText(text: "Tell me a short, funny story about a robot")
    ]
    
    let reply = try await session.reply(input: messages, config: .create())
    guard let message = reply.last?.message else {
        return
    }
    
    print("Reasoning: \(message.reasoning() ?? "empty")")
    print("Text: \(message.text() ?? "empty")")
}
```

</details>

<details>
<summary>TypeScript</summary>
<br>

Add the dependency:

```bash
pnpm add @trymirai/uzu@0.7.14
```

Run the code below:

```ts
import { ChatConfig, ChatMessage, ChatReplyConfig, Engine, EngineConfig } from '@trymirai/uzu';

async function main() {
    let engineConfig = EngineConfig.create();
    let engine = await Engine.create(engineConfig);

    let model = await engine.model('trymirai/Qwen3.5-0.8B-M');
    if (!model) {
        throw new Error('Model not found');
    }

    for await (const update of await engine.download(model)) {
        process.stdout.write(`\rDownload progress: ${(update.progress * 100).toFixed(2)}%`);
    }
    console.log();

    let session = await engine.chat(model, ChatConfig.create());

    let messages = [
        ChatMessage.system().withText('You are a helpful assistant'),
        ChatMessage.user().withText('Tell me a short, funny story about a robot')
    ];

    let reply = await session.reply(messages, ChatReplyConfig.create());
    let message = reply[0]?.message;

    if (message) {
        console.log('Reasoning: ', message.reasoning);
        console.log('Text: ', message.text);
    }
}

main().catch((error) => {
    console.error(error);
});
```

</details>

<details>
<summary>Kotlin</summary>
<br>

Add the dependency:

```kotlin
// settings.gradle.kts
includeBuild("<uzu checkout>/crates/legacy/uzu/bindings/kotlin")

// build.gradle.kts
dependencies {
    implementation("com.trymirai:uzu")
}
```

Build the engine for your machine first with `cargo tools build kotlin` in the uzu checkout. It runs on macOS (Apple
silicon, Metal), Linux and Windows (x86-64, Vulkan), and Android (below); the Vulkan requirements are in the
[CLI section](https://github.com/trymirai/uzu#cli) of the main README. The structured output example also uses
`org.json:json`.
On Windows, use a JDK whose bundled C++ runtime (`bin\msvcp140.dll`) is 14.40 or newer, such as Eclipse Temurin 27:
GPU drivers crash with an older one, like the 14.29 runtime of Android Studio's JDK.

An application on JDK 27 needs two settings: Kotlin 2.4 targets JVM 26 at most, so Java's target must match it, and
JNA loads the engine library, which the JDK warns about unless native access is enabled:

```kotlin
// build.gradle.kts
java { targetCompatibility = JavaVersion.toVersion(26) }

application {
    applicationDefaultJvmArgs = listOf("--enable-native-access=ALL-UNNAMED")
}
```

On Android, build the engine for arm64 with `cargo tools build kotlin --targets android`, which needs the Android NDK
and cargo-ndk (`cargo tools install kotlin`). The bindings come from the last target built, so this replaces the
desktop build. The app's Gradle settings also need the repository of rustls-platform-verifier, which checks the
engine's HTTPS certificates:

```kotlin
// settings.gradle.kts
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven("[https://github.com/rustls/rustls-platform-verifier/raw/maven-archive/android-release-support/maven/](https://github.com/rustls/rustls-platform-verifier/raw/maven-archive/android-release-support/maven/)") {
            content {
                includeGroup("org.rustls")
            }
        }
    }
}

// app/build.gradle.kts
android {
    defaultConfig {
        // The engine is built for arm64 only; without this filter the app also installs on other ABIs and fails at
        // launch.
        ndk { abiFilters += "arm64-v8a" }
    }
}
```

Set `minSdk = 31` and run on an arm64 device with Vulkan 1.3. An androidx.startup initializer merged into the app's
manifest sets the SDK up when the app's main process starts, so use the SDK from that process. It stores models in the
app's no-backup files directory. [`apps/playground-android`](https://github.com/trymirai/uzu/tree/main/apps/playground-android)
is a complete app.

Run the code below:

```kotlin
package com.trymirai.uzu.examples

import com.trymirai.uzu.Engine
import com.trymirai.uzu.EngineConfig
import com.trymirai.uzu.asFlow
import com.trymirai.uzu.create
import com.trymirai.uzu.shoji.ChatConfig
import com.trymirai.uzu.shoji.ChatMessage
import com.trymirai.uzu.shoji.ChatReplyConfig
import com.trymirai.uzu.system
import com.trymirai.uzu.user

suspend fun runQuickStart() {
    val engine = Engine.create(EngineConfig.create())

    val model = checkNotNull(engine.model("trymirai/Qwen3.5-0.8B-M")) { "Model not found" }
    engine.download(model).asFlow().collect { update ->
        println("Download progress: %.2f%%".format(update.progress() * 100))
    }

    val session = engine.chat(model, ChatConfig.create())

    val messages = listOf(
        ChatMessage.system().withText("You are a helpful assistant"),
        ChatMessage.user().withText("Tell me a short, funny story about a robot"),
    )

    val message = checkNotNull(session.reply(messages, ChatReplyConfig.create()).lastOrNull()?.message) {
        "Reply is empty"
    }

    println("Reasoning: ${message.reasoning() ?: "empty"}")
    println("Text: ${message.text() ?: "empty"}")
}
```

</details>

<br>

Everything from model downloading to inference configuration is handled automatically. Refer to the [documentation](https://docs.trymirai.com) for more examples and details on how to customize each step of the process.

## Development

`uzu` is a Rust crate with bindings for Swift and Kotlin ([uniffi-rs](https://github.com/mozilla/uniffi-rs)), Python ([pyo3](https://github.com/PyO3/pyo3)) and TypeScript ([napi-rs](https://github.com/napi-rs/napi-rs)). It runs on Metal, Apple Neural Engine (LFM3 prefill offload in this fork), Vulkan (experimental), and CPU.

`cargo tools` covers setup, builds, tests and examples for every language:

```bash
cargo tools setup                        # rustup, uv, pnpm, Rust targets, Metal toolchain, ...
cargo tools install typescript           # language-specific dependencies
cargo tools build rust --targets apple
cargo tools test python
cargo tools example swift chat
cargo run --release -p cli               # the CLI from source, same arguments as mirai
```

### Building & Testing with ANE Offload (Apple Silicon)

```bash
# Release build with ANE LFM3 prefill coprocessor enabled
# (Set EXTERNAL_TOOLCHAINS_DIR if using a standalone Apple Metal toolchain cryptex)
RUSTC_BOOTSTRAP=1 cargo build --release -p cli --features ane

# Run ANE -> Metal KV/conv state handoff parity test (16/16 greedy token parity)
RUSTC_BOOTSTRAP=1 cargo test -p uzu-engine --features ane gate6c_live_stream_ane_prefill_metal_decode_parity -- --nocapture

# Run dual-model primary/sidecar concurrency regression test
RUSTC_BOOTSTRAP=1 cargo test -p cli --features ane primary_and_sidecar_requests_start_on_independent_model_lanes -- --nocapture
```

### Local CPU Tests (no Metal toolchain needed)

Tests run in parallel by default (`.cargo/config.toml` no longer forces `RUST_TEST_THREADS=1`; the harness honours `RUST_TEST_THREADS` if you set it). Heavy tests (`real_weights|gate5|gate6|gate7`) run after the parallel batch, one at a time, and share one in-process lock; under `cargo nextest` by the `real-weights` test group in `.config/nextest.toml`.

```bash
RUSTC_BOOTSTRAP=1 cargo test -p uzu-engine --no-default-features --features cpu --lib
RUSTC_BOOTSTRAP=1 cargo test -p uzu-engine --no-default-features --features cpu,ane --lib
cargo test -p cli --no-default-features --features cpu
```

On the M4 Pro, run [`scripts/verify-m4.sh`](./scripts/verify-m4.sh) (see [`docs/m4-coder/HARDWARE_VERIFICATION.md`](./docs/m4-coder/HARDWARE_VERIFICATION.md)).

<details>
<summary>Vulkan on Linux and Windows</summary>

The Vulkan backend does not yet match the quality and stability of the Metal backend. It needs:

- the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) through `VULKAN_SDK`, or Slang 2026.17 or newer through `SLANG_DIR`, or `SLANG_INCLUDE_DIR` and `SLANG_LIB_DIR`
- libclang, which Windows finds through `LIBCLANG_PATH`
- a Vulkan 1.3 driver: a GPU's, or Mesa's lavapipe, which runs Vulkan on the CPU
- `VK_LAYER_KHRONOS_validation` (part of the SDK) for the library tests

On Linux, `nix develop` provides everything but the GPU driver.

</details>

## Troubleshooting

If you experience any problems with upstream `uzu`, please contact Mirai via [Discord](https://discord.com/invite/trymirai) or [email](mailto:contact@getmirai.co). For issues specific to the ANE coprocessor, dual-model server lanes, or speculative drafter integration, open an issue in this fork.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.