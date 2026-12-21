"""Step through the same deal with a human or a frozen policy."""
import tkinter as tk
from tkinter import ttk
from random import Random

from agents import RandomAgent
from environment import BlackjackEnvironment, hand_value
from main import load_agents

NAVY, FELT, GOLD, MILK = "#10243a", "#115451", "#ffd06b", "#fff9eb"


class Table:
    def __init__(self, root):
        self.root = root
        root.title("Blackjack   /   Policy lab")
        root.configure(bg=NAVY)
        self.env = BlackjackEnvironment()
        self.deals = Random()
        self.agents = {"Manual": None, "Random": RandomAgent(), **load_agents()}
        self.mode = tk.StringVar(root, "Manual")
        self.timer = None
        head = ttk.Frame(root, padding=10)
        head.pack(fill="x")
        menu = ttk.Combobox(head, state="readonly", textvariable=self.mode,
                            values=list(self.agents), width=16)
        menu.pack(side="left")
        menu.bind("<<ComboboxSelected>>", lambda _: self.replay())
        for name, command in [("New hand", self.new), ("Replay", self.replay)]:
            ttk.Button(head, text=name, command=command).pack(side="right", padx=3)
        self.canvas = tk.Canvas(root, width=660, height=438, bg=FELT, highlightthickness=0)
        self.canvas.pack()
        bar = ttk.Frame(root, padding=10)
        bar.pack(fill="x")
        self.buttons = []
        for name, command in [("Hit", lambda: self.step(1)), ("Stick", lambda: self.step(0)),
                              ("Agent step", self.step), ("Play / Pause", self.toggle)]:
            button = ttk.Button(bar, text=name, command=command)
            button.pack(side="left", expand=True, fill="x", padx=4)
            self.buttons.append(button)
        self.new()

    def new(self):
        self.seed = self.deals.getrandbits(32)
        self.replay()

    def replay(self):
        self.pause()
        self.env.reset(self.seed)
        self.draw("Your move" if self.mode.get() == "Manual" else "Choose Agent step or Play")

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def toggle(self):
        if self.timer is not None:
            self.pause()
        elif self.mode.get() != "Manual":
            self.tick()

    def tick(self):
        self.timer = None
        self.step()
        if not self.env.done:
            self.timer = self.root.after(950, self.tick)

    def step(self, action=None):
        if self.env.done:
            return
        if action is None:
            agent = self.agents[self.mode.get()]
            if agent is None:
                return
            action = agent.choose_action(self.env.state, explore=False)
        _, reward, done = self.env.step(action)
        message = "Hit" if action else "Stick"
        if done:
            self.pause()
            message += "   /   " + {1: "Win   +1", 0: "Draw   0", -1: "Loss   -1"}[reward]
        self.draw(message)

    def draw(self, message):
        env, c = self.env, self.canvas
        c.delete("all")

        def label(x, y, text, color=MILK, size=15):
            c.create_text(x, y, text=text, font=("Segoe UI", size, "bold"), fill=color)

        def cards(hand, y):
            spacing = min(80, 560 / max(1, len(hand)-1))
            for i, card in enumerate(hand):
                x = 330 + (i-(len(hand)-1)/2)*spacing
                c.create_rectangle(x-32, y-41, x+32, y+41, width=2,
                                   fill=MILK if card else NAVY, outline=GOLD)
                face = "A" if card == 1 else str(card) if card else "?"
                label(x, y, face, NAVY if card else GOLD, 23)

        dealer = env.dealer if env.done else [env.dealer[0], None]
        label(330, 25, f"DEALER   {hand_value(dealer)}" if env.done else "DEALER   /   Sticks on 17")
        cards(dealer, 96)
        total, up, soft = env.state
        label(330, 168, f"PLAYER   {total}" + ("   /   Usable ace" if soft else ""), GOLD)
        cards(env.player, 240)
        c.create_rectangle(0, 302, 660, 438, fill=NAVY, outline="")
        label(330, 330, message, GOLD, 17)
        agent = self.agents[self.mode.get()]
        if env.done:
            detail = "Replay this deal or start a new hand"
        elif self.mode.get() in ("Manual", "Random"):
            detail = "A counts as 1 or 11. All face cards count as 10."
        else:
            stick, hit = agent.q[env.state]
            detail = f"Estimated reward     Stick {stick:+.3f}     Hit {hit:+.3f}"
        label(330, 374, detail, MILK, 13)
        label(330, 410, f"State   ({total}, {up}, {soft})     /     {self.mode.get()}", "#8adfce", 11)
        for i, button in enumerate(self.buttons):
            enabled = not env.done and ((i < 2) == (agent is None))
            button.configure(state="normal" if enabled else "disabled")


if __name__ == "__main__":
    window = tk.Tk()
    Table(window)
    window.mainloop()
