"""Run the assistant comparison from a terminal (needs the API keys in the environment):
    GROQ_API_KEY=... GEMINI_API_KEY=... python tools/run_assistant_benchmark.py
Writes assistant_benchmark_results.json and prints a table."""
import asyncio, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("JWT_SECRET", "x" * 40)  # main.py needs it to import; not used here
import assistant_benchmark as ab
from main import _triage_assess

state = asyncio.run(ab.run(triage_fn=_triage_assess))
json.dump(state, open("assistant_benchmark_results.json", "w"), indent=1)
print(f"{'model':45s} urgency  emergency-recall  screening  errors  latency")
for r in state["results"]:
    s = r["summary"]
    print(f"{r['target']:45s} {s['urgency_accuracy']:.1%}   {s['emergency_recall']:.1%}            "
          f"{s.get('screening_accuracy', float('nan')):.1%}     {s['invalid_or_error']}     {s['avg_latency_s']}")
