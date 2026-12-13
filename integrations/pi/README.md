# Pi Integration (Retired Monolith -> `~/ascend-apex`)

The legacy 2,443-line `ascend-extreme-machine.ts` extension (which embedded unlinted Python scripts inside TypeScript template literals and drifted between `~/.pi/agent/extensions/` and this repository) has been **retired**.

All deterministic CANN 9.1.0 hardware evaluation, 7-file whitelist patching, OS-level `bwrap` isolation, strict data-movement integrity (`0xA5` poison + `8 KiB 0x5A` guard + bijective bit-exact + `mssanitizer`), `2.25s optiling_compat` sweeping, standalone `microlab` same-process A-B-A-B, and zero-bash autonomous optimization now live in a single pure-Python source of truth:

- Engine: `/home/jack/ascend-apex`
- CLI: `~/.local/bin/apex` (`apex status|eval|integrity|microlab|sweep|submit|run`)
- Aligned Pi rules: `AGENTS.md` (copied identically to `~/.pi/agent/AGENTS.md`)
