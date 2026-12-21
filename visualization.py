"""Generate readable SVG reports from the CSV files, without a plotting library."""
from xml.etree import ElementTree as ET

from main import RESULTS, load_agents, read

INK, PAPER, MINT, GOLD, RED = "#10243a", "#f7f5ed", "#61e2be", "#ffd06b", "#ff9987"


def rect(svg, x, y, w, h, fill, radius=4):
    ET.SubElement(svg, "rect", x=str(x), y=str(y), width=str(w), height=str(h),
                  fill=fill, rx=str(radius))


def label(svg, x, y, text, size=16, color=PAPER, anchor="middle"):
    ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color,
                  **{"font-size": str(size), "text-anchor": anchor}).text = str(text)


def sheet(title, height):
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                     viewBox=f"0 0 1040 {height}", **{"font-family": "Arial, sans-serif"})
    ET.SubElement(svg, "title").text = title
    rect(svg, 0, 0, 1040, height, INK, 20)
    label(svg, 35, 48, title, 30, PAPER, "start")
    return svg


def save(svg, name):
    ET.ElementTree(svg).write(RESULTS / name, encoding="utf-8")


def comparison():
    svg = sheet("Blackjack   /   20,000 matched test hands", 365)
    for x, color, name in [(240, MINT, "Win"), (450, GOLD, "Draw"), (630, RED, "Loss")]:
        label(svg, x, 95, name, 18, color)
    label(svg, 935, 95, "Mean reward")
    for i, row in enumerate(read("evaluation.csv")):
        y = 115 + i * 58
        label(svg, 36, y+23, row["agent"], 19, PAPER, "start")
        x = 195
        for field, color in zip(("wins", "draws", "losses"), (MINT, GOLD, RED)):
            pct = 100 * int(row[field]) / int(row["hands"])
            w = 6.5 * pct
            rect(svg, x, y, w-1, 36, color)
            label(svg, x+w/2, y+23, f"{pct:.1f}%", 11 if w < 50 else 15, INK)
            x += w
        label(svg, 935, y+23, row["mean_reward"], 18)
    save(svg, "comparison.svg")


def heatmaps(name, agent):
    svg = sheet(name + "   /   Decisions and estimated rewards", 980)
    label(svg, 35, 85, "H = hit     S = stick     |     Columns = dealer card     |     Rows = player total",
          17, GOLD, "start")
    for soft in (False, True):
        left = 75 + 506 * soft
        label(svg, left+222, 131, "Usable ace" if soft else "No usable ace", 21, MINT)
        for values in (False, True):
            top = 175 + 420 * values
            for col in range(10):
                label(svg, left+45*col+21, top-11, col+1 if col else "A")
            for row in range(10):
                y = top + row*33
                label(svg, left-25, y+20, 21-row)
                for col in range(10):
                    x = left + 45*col
                    state = (21-row, col+1, soft)
                    if values:
                        value = max(agent.q[state])
                        end = (97, 226, 190) if value >= 0 else (255, 153, 135)
                        rgb = [round(238+(v-238)*min(abs(value), 1)) for v in end]
                        color = "#%02x%02x%02x" % tuple(rgb)
                        text = f"{value:.2f}"
                    else:
                        hit = agent.choose_action(state, explore=False)
                        color, text = (MINT, "H") if hit else (GOLD, "S")
                    rect(svg, x, y, 42, 30, color)
                    label(svg, x+21, y+20, text, 13 if values else 16, INK)
    label(svg, 520, 552, "Estimated value = max Q     /     Coral: negative     ·     Mint: positive", 18)
    label(svg, 520, 955, "Estimates from 100,000 training hands. Rare situations can be noisy.", 16)
    save(svg, name.lower().replace(" ", "-") + ".svg")


if __name__ == "__main__":
    comparison()
    for name, agent in load_agents().items():
        heatmaps(name, agent)
