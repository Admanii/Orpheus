# Security & Privacy

## Privacy Design

Orpheus processes microphone audio **100% locally** on your machine:
- No audio, transcripts, or telemetry are ever sent over the network during runtime.
- Raw audio is never saved to disk unless you explicitly run `orpheus record`.
- The only network operation in the entire project is the opt-in `orpheus voice-setup` command, which downloads the official offline Vosk English model (`vosk-model-small-en-us-0.15`) from Alpha Cephei.
- Orpheus runs without Administrator rights by design (and Windows UIPI blocks `SendInput` into elevated windows).

## Reporting a Vulnerability

If you discover a security issue, please report it privately via **GitHub Security Advisories** ("Report a vulnerability" on the repository's **Security** tab) rather than opening a public issue.

Please include:
- A clear description of the issue and its potential impact.
- Steps to reproduce or a minimal proof of concept.
- Your OS version, Python version (or release bundle version), and Orpheus version.
