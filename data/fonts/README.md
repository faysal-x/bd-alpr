# Fonts (`data/fonts/`)

Place TrueType/OpenType fonts here. The renderer looks for:

| Script | Recommended file | Notes |
| ------ | ---------------- | ----- |
| Bangla | `NotoSansBengali-Regular.ttf`, `NotoSansBengali-Bold.ttf` | Free (SIL OFL). Also works: `Kalpurush.ttf`, `SolaimanLipi.ttf`, `Nikosh.ttf`. |
| English | `DejaVuSans-Bold.ttf`, `Arial.ttf` | Any bold Latin font works. |

Download Noto Sans Bengali from Google Fonts:
<https://fonts.google.com/noto/specimen/Noto+Sans+Bengali>

## How fonts are found

1. Paths listed under `fonts.bangla` / `fonts.english` in
   `config/train_config.yaml` (relative to the project root).
2. Any `.ttf` / `.otf` in this folder with a Bengali-sounding name
   (`bengali`, `bangla`, `kalpurush`, `solaiman`, `nikosh`, `vrinda`, `shonar`).
3. System font directories (`/usr/share/fonts`, `C:/Windows/Fonts`,
   `/Library/Fonts`, `~/.fonts`, ...), filtered by **actual Unicode cmap
   coverage** using `fontTools`.

If no Bengali-capable font exists, the renderer logs a warning and renders the
**transliterated English** text for Bangla plates, so no missing-glyph boxes
(□□□) are ever produced. Set `fonts.allow_transliteration_fallback: false` to
make this a hard error instead.

> Complex-script shaping: Pillow uses libraqm when available. Without Raqm,
> Bangla conjuncts and pre-base matras are drawn in logical order, which is close
> but not visually perfect. Training still works (labels are consistent), but for
> maximum realism install a Raqm-enabled Pillow or pre-render Bangla with
> HarfBuzz.
