# Security policy

## Status

Vastloom is archived. The project concluded in October 2026 and the repository was archived
on 2026-12-26. There are no supported versions, no security fixes are provided and
vulnerability reports are not accepted.

The sections below describe the archived design and trust boundaries; they are not a support
commitment.

## Scope

In scope:

- path traversal, arbitrary file access, unsafe process termination, model artifact corruption,
  malformed-model crashes, resource exhaustion and privacy failures in this repository;
- credential or secret exposure caused by this project;
- defects in the runtime, build scripts or release artifacts.

Out of scope:

- vulnerabilities in third-party models, weights, libraries or drivers; report those upstream;
- misconfiguration of a user's environment;
- model license questions and the consequences of running untrusted model code.

## Trust boundaries

- The native runtime processes local models, prompts and hardware metadata. Its only HTTP
  surface is the explicit `serve` command, which binds to 127.0.0.1 (loopback only, no
  remote interface); it does not transmit prompts or telemetry anywhere.
- `tools/import_hf_model.py` is a separate opt-in network tool. It downloads only explicitly
  pinned HTTPS artifacts, checks declared sizes and hashes, preserves free-disk headroom and
  publishes an immutable checkpoint atomically.
- Runnable `.sgm` manifests are fully SHA-256 verified by default. Direct `.sgtm` input and
  `--no-verify` are controlled-development modes and weaken identity verification.
- Original model weights are immutable. Derived data belongs in reconstructable cache or a
  separately validated, atomically published artifact.
- The watchdog observes by default. Process termination requires explicit `--enforce` plus
  matching PID and heartbeat checks.

## Handling of credentials

This project never asks for credentials in issues, pull requests or logs. Do not paste API keys,
tokens, cookies or personal data in a report. Redact secrets from logs before attaching them.

Vastloom cannot make untrusted model licenses safe, guarantee that a host has adequate
cooling, or prevent all consequences of running experimental native code. Keep backups,
start with the safe profile and review the plan before enabling large-model execution.
