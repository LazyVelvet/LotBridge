# LotBridge for The Sims 4

Import `.blueprint` lots from The Sims 4 directly into Blender — no Sims 4 Studio and no running game required.

> **Early experimental alpha (`v0.1.0-alpha`).** Visual glitches or import errors on unusual lots are still possible. LotBridge is strictly read-only — it never touches your save files and only reads your local game files and `.blueprint` lot files from `Tray`.

| In game | In Blender |
|---|---|
| ![In game](images/game.png) | ![In Blender](images/blender.png) |

*Example lot built by **SKYSOUL8** (from the Gallery).*

### 👉 [Download Latest Release (.zip)](https://github.com/LazyVelvet/LotBridge/releases/latest)

## Requirements

- **Blender 3.4.1** (used for all development testing; tested once on **4.4.3** where import succeeded, though stability on 4.x is not guaranteed — see Compatibility below)
- **Windows** (other operating systems are not tested)
- A local installation of **The Sims 4**

## Installation

1. Download **`LotBridge-v0.1.0-alpha.zip`** from **[Releases](https://github.com/LazyVelvet/LotBridge/releases/latest)**. Do not unpack it.
2. In Blender, go to **Edit → Preferences → Add-ons → Install…** (**Install from Disk…** in Blender 4.2+) and select the downloaded `.zip`.
3. Enable **Import-Export: LotBridge for The Sims 4**.

## Usage

1. In the add-on preferences, set **Game Folder**. By default, **Cache Folder** is created inside Blender's configuration directory.
2. Click **Rescan Game**. You only need to do this once, or after a game update.
3. In The Sims 4, save a lot to your library. Its files will appear in `Documents/Electronic Arts/The Sims 4/Tray`. Sort the `Tray` folder by **Date modified** (newest first) to easily find the `.blueprint` file you just saved.
4. Open **3D Viewport → Sidebar (`N`) → LotBridge**, click **Import .blueprint**, and select the desired `.blueprint` file.
5. **Tip:** Switch the viewport to **Solid** mode before importing, then switch to **Material Preview** afterwards. This helps Blender stay responsive on large lots and systems with limited VRAM.

> Leave **Skip Game Subfolders (optional, caution)** empty unless you specifically need to exclude subfolders inside the game folder. Skipped content will not be imported.

## What gets imported

LotBridge imports a wide range of build-mode elements, objects, and environmental data:

- **Architecture:** walls, half-walls, curved walls and rooms, rooms/platforms, foundations, stilts, vents, ceilings, and floors (including rotations).
- **Doors and windows:** including wall cutouts and glass materials.
- **Roofs:** multiple roof types, including curved and octagonal roofs, gables, roof trims, and ridge strips.
- **Structural elements:** stairs (including wide stairs), railings, ladders, fences, spandrels, gates, columns, exterior trims, and friezes.
- **Terrain and water:** terrain shape, terrain paint, pools, fountains, and ponds.
- **Objects and furniture:** furniture, counters, islands, cabinets, bars, trees, and plants.
- **Object details:** material variants and sink cutouts.
- **Textures:** Build Mode and object textures.

## Known limitations

### Unsupported features

- **Custom Content (CC)** from the game's `Mods` folder is not supported yet *(planned for a future update)*.
- Animated objects and animation resources are not imported. This includes effects and interactions that require the game to be running.

### Known bugs and visual issues

- Some column-related visual issues remain.
- Some lighting-related visual inconsistencies may occur.
- Water has no proper shader or material yet. Pools and ponds use a simple flat placeholder color or may appear white or untextured.
- Roof shapes, trims, corner offsets, ridge scaling, and intersecting gables may differ from the game.
- Some half-wall trim texture offsets may be incorrect.
- Occasional sloped foundation and stair edge cases.
- Fence posts may clip into columns.
- Some standalone railing posts may be missing.
- Unpainted terrain may display a flat green base.
- Materials use simplified shading and do not reproduce the game's full lighting and shadow behavior.

### Other limitations

- Items and textures from missing DLC packs are skipped or replaced with defaults.
- Horizon backdrops are skipped during import to avoid interfering with scene framing.
- Large lots may take a while to import.

## Compatibility

- **Blender 3.4.1:** Tested (primary target used throughout development).
- **Blender 4.4.3:** Tested once — installation, game indexing, and import succeeded, though overall stability on 4.x is not guaranteed. Material Preview took a few minutes to load and stayed very laggy, even with reduced settings, on the author's old GPU (GeForce GT 610M, 1 GB VRAM). Not tested on newer hardware.
- **Blender 5.x:** Not tested, as it does not run on the author's computer.
- Other Blender versions have not been tested.
- **Windows:** Tested. macOS and Linux are not tested.

## Reporting a problem

If you encounter an issue, please open a **GitHub Issue** and include:

- Your operating system and Blender version.
- The lot's Gallery name and creator ID, or a direct Gallery link, if available.
- A screenshot from the game and a screenshot from Blender (preferably from the same angle).
- The full error traceback from Blender's System Console, if any.

If the lot is not available in the Gallery, you can attach the `.blueprint` file instead. Put it in a `.zip` archive first, because GitHub Issues does not accept raw `.blueprint` files.

## Support

LotBridge is free to use. There are no donation links yet, as the project is still in early alpha, but support options will be added later.

## Credits

Created by **LazyVelvet**.

Built with AI assistance from **Claude** and **Gemini**.

## Disclaimer

LotBridge is an unofficial fan-made tool and is not affiliated with, endorsed by, or associated with Electronic Arts or Maxis.

No game files or assets are included. The add-on only reads files from your local game installation and Tray folder.

Provided "as is", without warranty of any kind.

## License

GPL-3.0 — see [LICENSE](LICENSE).
