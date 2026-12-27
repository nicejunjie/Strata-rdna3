# Recommended system setup (Linux, AMD RDNA3)

Operating-system settings that change Strata's speed or stability on AMD GPUs. The engine's own switches (command lines,
environment, planner tables) are in [RDNA3_SETTINGS.md](RDNA3_SETTINGS.md); this file is only about the OS around it.
Every number below was measured on the reference host (one or two RX 7900 XTX, gfx1100, Ryzen 9 9950X3D2, 128 GB DDR5,
Ubuntu, kernel 7.0). Nothing here overclocks or raises a power limit: all published numbers are at stock clocks and power.

## Summary

| Setting | Needed? | What it fixes | Measured |
|---|---|---|---|
| Memlock limit `unlimited` for the process that starts the engine | **Recommended** | random 0.4-1.4 s stalls (KFD stops every GPU queue while the kernel moves the expert arena's pages) | KFD queue evictions 7-20 a run -> 0; 4 streams 460 -> 507 tok/s; worst TTFT 1.0 -> 0.46 s |
| `vm.compact_unevictable_allowed = 0` | **Recommended** (with the memlock limit) | lets the locked arena stay out of memory compaction | needed for the line above |
| `vm.compaction_proactiveness = 0` | Recommended | background (proactive) compaction moving registered pages after model switches | 3 long IQ4 -> Q4 model-switch pairs: 0 compaction evictions |
| `amdgpu runpm=0` (no runtime BACO sleep) | Optional, multi-GPU idle hosts | a card that failed to wake from BACO after ~17,000 idle sleep/wake cycles (driven by a 60 s `amd-smi` poll) | costs ~15-25 W per idle card |
| GFXOFF off on one card | Only for a card that hangs at idle | a single flaky card's GFXOFF hangs | per card, never globally |
| systemd `MemoryMax` (not `MemoryHigh`) | If you cap the engine's memory | `MemoryHigh` counts the page cache `--mmap-experts` reads from: a 16K prompt stalled 8 min in `pread` | - |
| IOMMU | Nothing to change | the engine is safe in the default identity / passthrough mode | - |
| NUMA balancing | Nothing to change | multi-socket hosts: the engine sets a local memory policy on its registered ranges itself | - |

Tested and **not** helpful (leave at default): `vm.extfrag_threshold=1000`, `HSA_USE_SVM=0`, a memlock limit without
`vm.compact_unevictable_allowed = 0`.

## 1. Memlock limit

Which starts need it: Flash Next, and Qwen4 on two cards for one request at a time. Qwen4 with `--batch` on two cards, and on one card, keeps the experts in
memory of the graphics driver (GTT) when it fits; the kernel does not move that. The `expert arena:` line at start says which one is used. `STRATA_ARENA_GTT=1` asks for
driver memory on two cards for one request too: no stalls from compaction, long UD-Q8_K_XL prompts read about 3.5 % slower.

Why: the expert arena (host RAM that holds the experts not resident on the GPU, up to ~19 GiB) is registered with the GPU
driver. On ROCm that registration is an HMM mirror, not a pin: when the kernel's compaction (`kcompactd`) migrates one of
its pages, KFD evicts **every** queue of the engine and restores it, 0.4-1.4 s each time. The engine locks the arena as it
faults in (`mlock2(MLOCK_ONFAULT)`), which keeps compaction away - but only when the memlock limit allows it. Most
distributions default to 8 MiB; then the lock is refused and the engine prints a `WARNING` at start.

How (pick the one that matches how the engine starts):

```bash
# a shell or script
ulimit -l unlimited            # needs the hard limit raised first (limits.d below) or root

# every login session of the user (/etc/security/limits.d/90-strata-memlock.conf), then log in again
<user>  soft  memlock  unlimited
<user>  hard  memlock  unlimited

# a system service: in the unit or a drop-in (sudo systemctl edit <unit>)
[Service]
LimitMEMLOCK=infinity

# a USER service (systemctl --user): the user manager's own hard limit caps its units, so raise both
#   /etc/systemd/system/user@<uid>.service.d/memlock.conf      [Service] LimitMEMLOCK=infinity
#   ~/.config/systemd/user/<unit>.service.d/memlock.conf       [Service] LimitMEMLOCK=infinity
# then: sudo systemctl daemon-reload; systemctl --user daemon-reload; restart the unit (the user manager takes the new
# limit at its next start; `sudo prlimit --pid <pid> --memlock=unlimited:unlimited` applies it to running processes now)

# Docker
docker run ... --ulimit memlock=-1 ...
```

Check: `grep "locked memory" /proc/<engine pid>/limits` shows `unlimited`, and the engine's start log has no memlock
`WARNING`. While it runs, `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms` should stay at 0.

Cost: the locked pages cannot be swapped. They are the arena the engine keeps resident anyway; size RAM for it as before.

## 2. Compaction sysctls

```bash
printf 'vm.compact_unevictable_allowed = 0\n' | sudo tee /etc/sysctl.d/60-strata-compaction.conf
printf 'vm.compaction_proactiveness = 0\n'    | sudo tee /etc/sysctl.d/90-strata-compaction.conf
sudo sysctl --system
```

`compact_unevictable_allowed = 0` keeps compaction off locked (unevictable) pages: with section 1 it removes the stalls.
`compaction_proactiveness = 0` stops background compaction; on-demand compaction still runs when an allocation needs it.
Check: `sysctl vm.compact_unevictable_allowed vm.compaction_proactiveness`. Revert: delete the two files, `sysctl --system`.

## 3. GPU power management (optional)

Runtime BACO sleep (`runpm`) parks an idle card at a few watts. On the reference host one card failed to wake from it
after ~17,000 sleep/wake cycles and needed a power cycle; a periodic `amd-smi` poll was waking it every minute. If you
poll GPUs or run them for days, either stop the poll or keep the cards awake:

```bash
echo 'options amdgpu runpm=0' | sudo tee /etc/modprobe.d/amdgpu-no-runpm.conf && sudo update-initramfs -u
```

A card that hangs with GFXOFF can have it turned off alone (`amdgpu_gfx_off` in debugfs, per card at boot from a small
service); do not turn it off on healthy cards.

## 4. What not to change

- **Power limit, clocks, memory speed:** all numbers are at stock power limits and the board's rated memory profile.
  No setting in this repository raises them.
- **IOMMU:** identity / passthrough (the default on most desktop boards) is supported. `amd_iommu=force_isolation` is not
  needed.
- **`MemoryHigh`** in a systemd unit around the engine (see the summary): use `MemoryMax`.

More background: [AMD_HIP.md](AMD_HIP.md) ("Pages the kernel moves", memory reclaim).
