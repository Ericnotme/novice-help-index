"""Post-hoc alternative numerator. Same denominator, test days and controls as run.py."""
import argparse
import json
from pathlib import Path
import re

if __package__:
    from . import run
else:
    import run

# Deliberately exclude 'should I buy', recommendations and price direction.
OPERATIONS = re.compile(
    r"\b(?:how|where) (?:do|can|could|would) (?:i|we|one|you) "
    r"(?:(?:actually|directly|physically|first|go about|start) )?"
    r"(?:buy|purchase|sell|trade|transfer|deposit|withdraw|redeem|open|set up|place|execute|cancel|close|"
    r"buying|selling|trading|opening|transferring)\b|"
    r"\bhow (?:to|does one) (?:buy|sell|purchase|trade|transfer|withdraw|redeem|open|place|cancel)\b|"
    r"\b(?:why (?:can(?:not|'t)|am i unable to) (?:i |we )?(?:buy|sell|trade|withdraw|transfer)|"
    r"how (?:long|many (?:days|hours)))\b[^.?!]{0,90}\b"
    r"(?:shares?|stock|settle|settlement|funds?|money|transfer|proceeds|withdraw|account|cash)\b|"
    r"\b(?:what is|what's|is there|do i need) (?:a |the )?minimum "
    r"(?:amount|number|deposit|investment|balance|order)\b|"
    r"\b(?:when|what time) (?:do|does|can|will) (?:the )?(?:stock )?(?:markets?|exchange) (?:open|close)\b"
)


def evaluate(directory):
    reference = json.loads(Path(__file__).with_name("result.json").read_text())
    out = run.run(directory, OPERATIONS)
    for k in ("archive_sha256", "market_sha256", "first_oos_day", "last_oos_day",
              "n_oos", "oos_positives", "nonoverlapping_positive_windows"):
        if out[k] != reference[k]:
            raise ValueError(f"mismatched input or outcome: {k}")
    if abs(out["M0"]["brier"] - reference["M0"]["brier"]) > 1e-10:
        raise ValueError("changed baseline")
    out["marker"] = "operation question regex v1; novice keys refer to this marker only"
    out["status"] = "exploratory_post_hoc_shared_test_period"
    out["scope"] = "Alternate numerator after viewing the English novice result. No independent replication."
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("private", type=Path)
    print(json.dumps(evaluate(p.parse_args().private), indent=2, allow_nan=False))
