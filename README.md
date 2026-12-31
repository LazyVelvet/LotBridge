# LotBridge for The Sims 4

Import `.blueprint` lots from The Sims 4 directly into Blender — no Sims 4 Studio and no running game required.

> **Early experimental alpha.** Strictly read-only: LotBridge never touches your save files and only reads your local game files, optional `Mods` folder, and `.blueprint` files from `Tray`.

| In game | In Blender (`v0.4.0-alpha`) |
|---|---|
| ![In game](images/game.png) | ![In Blender](images/blender.png) |

*Example lot built by **SKYSOUL8** (from the Gallery). Imported with LotBridge **v0.4.0-alpha**.*

### 👉 [Download Latest Release (.zip)](https://github.com/LazyVelvet/LotBridge/releases/latest) • [Join Discord](https://discord.gg/4FjSYQGpug) • [Watch Demo (YouTube)](https://www.youtube.com/watch?v=WX2F_LkVP94)

---

## What it is

LotBridge is a Blender add-on for **Windows** (primary target: **Blender 3.4.1**) that imports The Sims 4 lots from your local installation, including architecture, curved walls, roofs, trims, stairs, doors & windows, terrain & water, furniture, vegetation, Build/Buy CC, and textures.

See **[Releases](https://github.com/LazyVelvet/LotBridge/releases)** for version-specific changes, compatibility notes, and known issues.

## How to use

### Install
1. Download the latest **`.zip`** from **[Releases](https://github.com/LazyVelvet/LotBridge/releases/latest)**. Do not unpack it.
2. In Blender: **Edit → Preferences → Add-ons → Install…** (**Install from Disk…** in Blender 4.2+), pick the `.zip`, and enable **Import-Export: LotBridge for The Sims 4**.

*(Updating from an older version? Disable and **Remove** the old version first, then restart Blender before installing the new `.zip`.)*

### Quick start
1. In add-on preferences, set **Game Folder** (and optionally **Mods Folder** for CC, plus **Max CC Texture Size** if VRAM is limited).
2. Click **Scan Game & CC** (or **Scan Game**). Rescan after game updates or adding CC.
   - **Tip for CC users:** Rescanning `Mods` clears the CC texture cache — run **File → External Data → Pack Resources** before saving a `.blend` file that uses CC.
3. In The Sims 4, save a lot to your library (`.blueprint` appears in `Documents/Electronic Arts/The Sims 4/Tray` — sort by **Date modified** to find it quickly).
4. Open **3D Viewport → Sidebar (`N`) → LotBridge**, click **Import .blueprint**, and pick the lot. Switch to **Solid** mode before importing large lots to keep Blender responsive.

### Reporting a bug
Open a **GitHub Issue** or post in `#bug-reports` on **[Discord](https://discord.gg/4FjSYQGpug)** with your OS, Blender version, screenshots (game vs. Blender), console error (if any), and the `.blueprint` (zipped).

## Support

LotBridge is free to use. There are no donation links yet, as the project is still in early alpha, but support options will be added later.

---

**Credits:** Created by **LazyVelvet**. Built with AI assistance from **Claude** and **Gemini**.

**Disclaimer:** Unofficial fan-made tool; not affiliated with or endorsed by Electronic Arts or Maxis. No game files are included. Provided "as is", without warranty of any kind.

**License:** GPL-3.0 — see [LICENSE](LICENSE).
