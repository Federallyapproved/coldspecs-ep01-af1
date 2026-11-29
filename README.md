# ColdSpecs Ep01 — Air Force One (`1080×1920`, 30 FPS)

### Watch & Download Full Video (with Synced Voiceover + Sub-Bass Audio)
- **[Direct Download `coldspecs_ep01_af1.mp4` (50.6 MB — GitHub Release v1.0.0)](https://github.com/Federallyapproved/coldspecs-ep01-af1/releases/download/v1.0.0/coldspecs_ep01_af1.mp4)**
- **[Open Web Video Player (GitHub Pages)](https://federallyapproved.github.io/coldspecs-ep01-af1/)**
- **[View Release Page (`v1.0.0`)](https://github.com/Federallyapproved/coldspecs-ep01-af1/releases/tag/v1.0.0)**

---

## Animated Highlight Reel
![ColdSpecs Ep01 Highlight Reel](assets/coldspecs_preview_reel.gif)

---

## 5-Beat Engineering Cutaway Stills (`1080 × 1920`)

| Beat 1 — Presidential Livery & Seamless Loop | Beat 1 — Primer Wipe & 5-Jet Formation |
| :---: | :---: |
| ![Beat 1 Loop](assets/beat1_presidential_loop.png) | ![Beat 1 Wipe](assets/beat1_primer_wipe.png) |

| Beat 2 — Red Transaero Mojave Cutaway | Beat 3 — Belly Laser Cuts, Cracks & Cyan Cables |
| :---: | :---: |
| ![Beat 2 Mojave](assets/beat2_transaero_cutaway.png) | ![Beat 3 Belly](assets/beat3_belly_cracks.png) |

| Beat 4 — Gold Qatari Jet Server Rack Swap | Beat 5 — Lufthansa 8 Engines + Canopies Exploded |
| :---: | :---: |
| ![Beat 4 Qatar](assets/beat4_qatar_racks.png) | ![Beat 5 Lufthansa](assets/beat5_lufthansa_exploded.png) |

---

## Specifications & Pipeline Files
- **`coldspecs_ep01_af1.mp4`** — `1080×1920` (`9:16`), `30.00 fps`, `2,826` frames (`94.200s`), `H.264 High` (`CRF 18`) + `AAC 192k`, `0` black frames, pixel-exact Frame 1 ↔ Frame 2826 loop seam.
- **`extract_timing.py` / `timing.json`** — `faster-whisper` (`small.en`) word-level timestamp extraction (231 words) and 5-beat mapping.
- **`convert_747.py` / `747.glb` / `747.obj`** — GPL-2.0 FlightGear Boeing 747 mesh converter.
- **`scene_af1.py`** — Headless Blender (`BLENDER_EEVEE` / `BLENDER_EEVEE_NEXT`) 5-jet choreography, animated Boolean hull cutaways with glowing orange rims, exploding seats, belly laser cuts, server rack swap, and CAD exploded engines.
- **`assemble.py` / `captions.ass`** — Safe-zone `Montserrat ExtraBold` `72pt` uppercase captions (`MarginV=600`) with amber-gold keyword highlights, `-24dB` `45Hz+90Hz` sub-bass tension drone + beat whooshes, and FFmpeg mux/verification.
