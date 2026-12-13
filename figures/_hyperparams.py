"""Render the shared-hyperparameter figure used by the README and the paper."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "hyperparameters.png"
FONT = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")

BG = (246, 243, 236)
INK = (32, 36, 40)
MUTED = (88, 94, 100)
CARD = (255, 255, 255)
LINE = (228, 222, 212)
ZEBRA = (250, 248, 244)

COLUMNS = [
    ("ACT", (30, 78, 128)),
    ("SAC", (14, 110, 86)),
    ("Switch", (176, 90, 24)),
]

# Same row in every column. A dash means that model does not use the setting.
ROWS = [
    ("Optimizer", "Rule that applies each update", "AdamW", "Adam", "Adam"),
    ("Learning rate", "Size of each weight update", "1e-4", "3e-4", "3e-4"),
    ("Batch size", "Samples used in one update", "32", "128", "128"),
    ("Discount", "Weight of a later reward", "—", "0.95", "0.999"),
    ("Training run", "Length of the saved checkpoint", "128 epochs", "280,000 steps", "300 episodes"),
    ("Hidden layers", "Width of each hidden layer", "2 × 128", "2 × 256", "2 × 128"),
    ("Loss", "Quantity each update reduces", "L1 + KL 0.001", "Bellman + entropy", "Huber"),
    ("Replay buffer", "Past transitions kept for updates", "—", "100,000", "50,000"),
    ("Target update", "How fast the target network follows", "—", "τ = 0.05", "every 200 updates"),
]


def main():
    width = 1500
    margin = 28
    label_w = 390
    col_w = (width - 2 * margin - label_w) // 3
    row_h = 68
    header_h = 64
    title_h = 86
    footer_h = 46
    height = title_h + header_h + row_h * len(ROWS) + footer_h

    title_font = ImageFont.truetype(str(FONT_BOLD), 32)
    head_font = ImageFont.truetype(str(FONT_BOLD), 26)
    name_font = ImageFont.truetype(str(FONT_BOLD), 20)
    note_font = ImageFont.truetype(str(FONT), 16)
    value_font = ImageFont.truetype(str(FONT_BOLD), 22)
    footer_font = ImageFont.truetype(str(FONT), 16)

    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    draw.text((margin, 26), "Training hyperparameters", font=title_font, fill=INK)

    table_top = title_h
    table_h = header_h + row_h * len(ROWS)
    draw.rounded_rectangle(
        (margin, table_top, width - margin, table_top + table_h),
        radius=14,
        fill=CARD,
        outline=LINE,
        width=2,
    )

    def col_x(index):
        return margin + label_w + index * col_w

    draw.rectangle((margin + 2, table_top + 2, width - margin - 2, table_top + header_h), fill=(238, 234, 226))
    for index, (name, accent) in enumerate(COLUMNS):
        x = col_x(index)
        label = name
        label_w_px = draw.textlength(label, font=head_font)
        draw.text((x + (col_w - label_w_px) / 2, table_top + 16), label, font=head_font, fill=accent)
        draw.rectangle((x, table_top + header_h - 4, x + col_w, table_top + header_h), fill=accent)

    for row_index, (name, note, *values) in enumerate(ROWS):
        y = table_top + header_h + row_index * row_h
        if row_index % 2 == 1:
            draw.rectangle((margin + 2, y, width - margin - 2, y + row_h), fill=ZEBRA)
        draw.text((margin + 22, y + 12), name, font=name_font, fill=INK)
        draw.text((margin + 22, y + 38), note, font=note_font, fill=MUTED)
        for index, value in enumerate(values):
            x = col_x(index)
            value_w = draw.textlength(value, font=value_font)
            fill = MUTED if value == "—" else INK
            draw.text((x + (col_w - value_w) / 2, y + 20), value, font=value_font, fill=fill)
        if row_index:
            draw.line((margin + 16, y, width - margin - 16, y), fill=LINE, width=1)

    footer = "Dashes mark settings used only by the reinforcement-learning updates. ACT is trained by cloning demonstrations."
    draw.text((margin, height - 30), footer, font=footer_font, fill=MUTED)
    image.save(OUT, "PNG")
    print(f"wrote {OUT} {image.size}")


if __name__ == "__main__":
    main()
