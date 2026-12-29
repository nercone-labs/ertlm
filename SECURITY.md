# Security policy

## Supported versions

ErtLM is before 1.0: security fixes are released for the **latest minor
version** only, and are not backported. Upgrade to the latest release to
receive them.

| Version | Supported |
|---|---|
| Latest minor | Yes |
| Anything older | No |

## Reporting a vulnerability

**Do not open a public issue or pull request for a vulnerability.** Report it
privately through GitHub Security Advisories:

<https://github.com/nercone-labs/ertlm/security/advisories/new>

Please include:

- the version (or commit) affected, the platform, and the device (CPU, or
  the GPU and what it is reached through: Vulkan, CUDA, HIP, Metal);
- which part is affected (for example the GGUF reader, the OpenAI-compatible
  API, a GPU kernel);
- how to reproduce it: a request, a model file or a short program, and what
  happens compared with what should happen;
- the impact as you understand it.

You will get an answer in the advisory. Once a fix is released the advisory is
published, and you can be credited in it if you wish.

## Scope

In scope is everything in this repository:

- the HTTP server (`ertlm-server`): everything reachable by a client, through
  any of the three APIs;
- the GGUF reader (`ertlm-gguf`) and the model loading that follows it: a
  model file must not be able to cause memory unsafety, however it is built;
- the tokenizer and chat templates (`ertlm-tokenizer`, `ertlm-chat`),
  including text from users or tools that produces control tokens or escapes
  its place in the prompt;
- the CPU and GPU kernels (`ertlm-quant`, `ertlm-compute`, `ertlm-device`, `ertlm-kernels`) and their safe Rust
  interfaces;
- the `ertlm` command and release artifacts built from this repository.

Examples of what counts: memory unsafety; a panic or abort reachable from a
request; a request that bypasses API keys; a web page that gets a browser to
use a server without API keys (a request from another origin, or to a host
name the page pointed at the server); prompt injection through special
tokens in user or tool text; output of a model that runs as code in the web interface,
or leaves the sandbox of its preview; output of a model, or a name in a model file, that controls the
terminal `ertlm` runs in; a client that learns of the prompts of another API key;
a request that exhausts memory or holds the
engine beyond the documented limits; an out-of-bounds GPU access reachable
from the safe API.

Out of scope:

- what a model says: ErtLM runs models, it does not make their output safe;
- the prompt cache shared between clients that use the same API key, or a server without keys, which is
  documented (`docs/api.md`): give each user a key, or each group of users who trust each other;
- denial of service on a server listening beyond 127.0.0.1 without API keys,
  or from settings that raise the documented limits;
- vulnerabilities in dependencies (soyokaze, mibri, tokio, GPU drivers, ...) that
  ErtLM does not make worse; report those upstream;
- issues that need an attacker to already control the process, its
  configuration or the machine.
