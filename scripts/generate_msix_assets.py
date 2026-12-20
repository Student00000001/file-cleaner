"""Generate crisp PNG icon assets for MSIX packaging and Microsoft Store listing."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "packaging" / "msix_assets"
LISTING_OUT = ROOT / "dist" / "StoreListing_300x300.png"


def _draw_app_icon(canvas_size: int, *, plated: bool = True) -> Image.Image:
    """Render the Nebula File Cleaner AI icon at 4x supersampling for sharp edges."""
    scale = 4
    s = canvas_size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if plated:
        # Deep indigo-to-blue gradient rounded background card
        card = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        cd = ImageDraw.Draw(card)
        pad = int(s * 0.06)
        r = int(s * 0.22)
        cd.rounded_rectangle((pad, pad, s - pad, s - pad), radius=r, fill=(18, 28, 56, 255))

        # Diagonal soft glow
        glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        for i in range(18):
            frac = i / 17.0
            rad = int(s * (0.68 - frac * 0.34))
            alpha = int(10 + frac * 12)
            cx = int(s * 0.28)
            cy = int(s * 0.24)
            gd.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(59, 130, 246, alpha))
        for i in range(14):
            frac = i / 13.0
            rad = int(s * (0.55 - frac * 0.30))
            alpha = int(8 + frac * 10)
            cx = int(s * 0.78)
            cy = int(s * 0.78)
            gd.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(99, 102, 241, alpha))

        mask = Image.new("L", (s, s), 0)
        ImageDraw.Draw(mask).rounded_rectangle((pad, pad, s - pad, s - pad), radius=r, fill=255)
        img = Image.composite(Image.alpha_composite(card, glow), img, mask)
        draw = ImageDraw.Draw(img)

        # Subtle inner border
        draw.rounded_rectangle(
            (pad, pad, s - pad, s - pad),
            radius=r,
            outline=(120, 165, 255, 85),
            width=max(2, int(s * 0.012)),
        )

    # Back faded photo card (tilted slightly left — represents removed duplicate/blur shot)
    back_w = int(s * 0.44)
    back_h = int(s * 0.36)
    back = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    bd = ImageDraw.Draw(back)
    bx0, by0 = int(s * 0.20), int(s * 0.27)
    bd.rounded_rectangle(
        (bx0, by0, bx0 + back_w, by0 + back_h),
        radius=int(s * 0.045),
        fill=(71, 85, 105, 185),
        outline=(148, 163, 184, 210),
        width=max(2, int(s * 0.016)),
    )
    back_rot = back.rotate(10, resample=Image.Resampling.BICUBIC, center=(s * 0.42, s * 0.45))
    img = Image.alpha_composite(img, back_rot)
    draw = ImageDraw.Draw(img)

    # Front crisp photo card (kept best shot)
    fx0, fy0 = int(s * 0.31), int(s * 0.33)
    fx1, fy1 = int(s * 0.78), int(s * 0.71)
    fr = int(s * 0.05)
    draw.rounded_rectangle(
        (fx0, fy0, fx1, fy1),
        radius=fr,
        fill=(24, 38, 72, 255),
        outline=(96, 165, 250, 255),
        width=max(2, int(s * 0.022)),
    )
    # Mountain silhouette inside kept photo
    draw.polygon(
        [
            (fx0 + int((fx1 - fx0) * 0.12), fy1 - int((fy1 - fy0) * 0.16)),
            (fx0 + int((fx1 - fx0) * 0.40), fy0 + int((fy1 - fy0) * 0.36)),
            (fx0 + int((fx1 - fx0) * 0.65), fy1 - int((fy1 - fy0) * 0.16)),
        ],
        fill=(56, 189, 248, 255),
    )
    draw.polygon(
        [
            (fx0 + int((fx1 - fx0) * 0.42), fy1 - int((fy1 - fy0) * 0.16)),
            (fx0 + int((fx1 - fx0) * 0.68), fy0 + int((fy1 - fy0) * 0.28)),
            (fx0 + int((fx1 - fx0) * 0.89), fy1 - int((fy1 - fy0) * 0.16)),
        ],
        fill=(34, 197, 94, 245),
    )
    # Sun dot
    sx = fx0 + int((fx1 - fx0) * 0.24)
    sy = fy0 + int((fy1 - fy0) * 0.28)
    sr = max(2, int(s * 0.036))
    draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(253, 224, 71, 255))

    # Crisp 4-point AI sparkle (top-right corner of kept photo, cleanly separated)
    sp_cx, sp_cy = int(s * 0.79), int(s * 0.22)
    sp_r = int(s * 0.088)
    sp_i = int(sp_r * 0.30)
    draw.polygon(
        [
            (sp_cx, sp_cy - sp_r),
            (sp_cx + sp_i, sp_cy - sp_i),
            (sp_cx + sp_r, sp_cy),
            (sp_cx + sp_i, sp_cy + sp_i),
            (sp_cx, sp_cy + sp_r),
            (sp_cx - sp_i, sp_cy + sp_i),
            (sp_cx - sp_r, sp_cy),
            (sp_cx - sp_i, sp_cy - sp_i),
        ],
        fill=(186, 230, 253, 255),
    )

    return img.resize((canvas_size, canvas_size), Image.Resampling.LANCZOS)


def _draw_wide_tile(width: int, height: int, logo_size: int) -> Image.Image:
    canvas = Image.new("RGBA", (width, height), (15, 21, 38, 255))
    icon = _draw_app_icon(logo_size, plated=True)
    x = (width - logo_size) // 2
    y = (height - logo_size) // 2
    canvas.alpha_composite(icon, (x, y))
    return canvas


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    LISTING_OUT.parent.mkdir(parents=True, exist_ok=True)

    _draw_app_icon(50, plated=True).save(ASSETS_DIR / "StoreLogo.png")
    _draw_app_icon(44, plated=True).save(ASSETS_DIR / "Square44x44Logo.png")
    _draw_app_icon(24, plated=False).save(ASSETS_DIR / "Square44x44Logo.targetsize-24_altform-unplated.png")
    _draw_app_icon(48, plated=False).save(ASSETS_DIR / "Square44x44Logo.targetsize-48_altform-unplated.png")
    _draw_app_icon(256, plated=False).save(ASSETS_DIR / "Square44x44Logo.targetsize-256_altform-unplated.png")
    _draw_app_icon(150, plated=True).save(ASSETS_DIR / "Square150x150Logo.png")
    _draw_wide_tile(310, 150, 118).save(ASSETS_DIR / "Wide310x150Logo.png")
    _draw_wide_tile(620, 300, 190).save(ASSETS_DIR / "SplashScreen.png")
    _draw_app_icon(300, plated=True).save(LISTING_OUT)

    print(f"[OK] Generated MSIX assets in {ASSETS_DIR}")
    print(f"[OK] Generated Store listing icon at {LISTING_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
