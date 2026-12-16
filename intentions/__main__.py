"""Compare shared and independent planning on identical observations."""
import argparse
import json

from .agent import Agent
from .domain import Change, documents, facts


def compare(disrupt=False):
    runs = []
    for shared in (True, False):
        world, goals = documents()
        if disrupt:
            world.events[2] = Change(facts("A", "formatted"), facts("A", "reviewed"))
        runs.append(Agent(world, goals, shared=shared).run())
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Show full traces in JSON")
    parser.add_argument("--disrupt", action="store_true", help="Format A externally before tick 2")
    args = parser.parse_args()
    runs = compare(args.disrupt)
    if args.json:
        print(json.dumps(runs, indent=2))
        return
    for row in runs:
        print(row["mode"].upper(), row["status"])
        for event in row["trace"]:
            if event["event"] in {"execute", "refresh"}:
                print(f"  {event['tick']:2}  {event['id']}  {event['event']} {event['detail']}".rstrip())
        for key, value in row["metrics"].items():
            print(f"  {key:24} {value:4}")
    print("Planner calls measure reuse. They do not measure elapsed time.")


if __name__ == "__main__":
    main()
