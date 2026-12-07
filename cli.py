"""Command-line interface for the SpendWise agent.

Usage:  python cli.py            (interactive)
Commands: just type an expense ('swiggy 450 dinner') or a question ('can I afford 5000 shoes?').
Special: /demo  load demo data | /insights | /goals | /help | /quit
"""
from agent import SpendWiseAgent
from agent.demo_data import load_demo


def main() -> None:
    bot = SpendWiseAgent()
    print("SpendWise Agent ready. Type an expense, a question, or /help.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/help":
            print(bot.chat("help"))
        elif text == "/demo":
            print(f"Loaded {load_demo(bot)} demo transactions.")
        elif text == "/insights":
            for r in bot.insights():
                print(f"[{r['severity']}] {r['message']} -> {r['action']}")
        elif text == "/goals":
            print(bot.chat("goals"))
        elif text.endswith("?") or text.split()[0].lower() in {"how", "what", "can", "should", "show", "my", "any", "which"}:
            print(bot.chat(text))
        else:
            r = bot.step(text)
            for line in r.trace:
                print("  ", line)
            print(r.summary)
            if r.needs_confirmation:
                ans = input("category (Enter to accept, or type one of the alternatives): ").strip()
                if ans:
                    print(bot.teach(r.txn_id, ans))
            for a in r.alerts:
                print("!!", a)


if __name__ == "__main__":
    main()
