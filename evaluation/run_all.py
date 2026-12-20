"""Re-run every experiment against the current data/qrels.json and write one results page.

    python -m evaluation.run_all              # RAG included if GEMINI_API_KEY is set (cached)
    python -m evaluation.run_all --no-rag     # baselines only, no API calls
    python -m evaluation.run_all --skip-experiments   # only rebuild data/eval/ and RESULTS.md

Steps
  1. ranking.sweep  (k=5 and k=10)           -> data/sweep_results.json, data/eval/sweep_k10.json
  2. summarization.run_eval                   -> data/summary_results.json, data/summaries/outputs.json
                                                 (+ the blinded human-check sheet when RAG ran)
  3. evaluation.retrieval_eval                -> data/eval/retrieval_eval.json
  4. evaluation.summary_eval                  -> data/eval/summary_eval.json
  5. evaluation.results_md                    -> evaluation/RESULTS.md (every number for the report)

Run it again whenever the corpus, the labels or a ranker/summarizer changes, so the README tables,
the Streamlit "Results" tab and the report all come from the same run.
"""
import os
import subprocess
import sys

from . import retrieval_eval, summary_eval, results_md


def sh(*args):
    print(f"\n$ python {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main(argv):
    rag = summary_eval.has_rag_key() and "--no-rag" not in argv
    os.makedirs("data/eval", exist_ok=True)
    if "--skip-experiments" not in argv:
        sh("-m", "ranking.sweep", "--k", "5")
        sh("-m", "ranking.sweep", "--k", "10", "--out", "data/eval/sweep_k10.json")
        sh("-m", "summarization.run_eval", *(["--human-sheet"] if rag else ["--no-rag"]))
        if not rag:
            print("\n[run_all] RAG skipped: no GEMINI_API_KEY in the environment or .env "
                  "(see summarization/README.md). Baselines only.", flush=True)
    print("\n[run_all] per-query retrieval scores and significance tests", flush=True)
    retrieval_eval.run()
    print("[run_all] ROUGE against references, summary tests, correlations", flush=True)
    summary_eval.run()
    results_md.write()
    print(f"\n[run_all] wrote {results_md.OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
