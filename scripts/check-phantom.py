"""Check this invocation's oracle runs, independent of historical scorecards."""

import json
import sys

from radion.bench.service import open_service


def main() -> None:
    results = json.load(sys.stdin)["results"]
    service = open_service()
    pack = service.pack("phantom-chest-ct")
    if not results or [r["task_id"] for r in results] != [t.id for t in pack.tasks]:
        sys.exit("Incomplete phantom run. Check the installed task pack.")
    print(f"Synthetic CT, pack digest: {pack.digest}")
    for result in results:
        task = result["task_id"]
        if not result["answered"] or not result["run_id"]:
            sys.exit(f"Oracle failed on {task}: {result['error']}. Check the private answers.")
        run = service.ledger.get_run(result["run_id"])
        if run is None or run.task_id != task or run.pack_digest != pack.digest:
            sys.exit(f"Missing or mismatched ledger entry for {task}")
        grade = (run.score or {}).get("grade", {})
        if not grade.get("passed") or grade.get("score") != 1.0:
            sys.exit(f"Oracle missed {task}. Inspect ./scripts/try-it.sh --replay {run.run_id}")
        print(f"{task}: score={grade['score']} {run.run_id}")

    replay = service.replay(results[0]["run_id"])
    if replay["differed"] or not replay["reproduced"]:
        sys.exit(f"Replay failed for {replay['run_id']}: {replay['differed']}")
    print(
        f"Replay {replay['run_id']}: {replay['reproduced']} reproduced, "
        f"{replay['verified_by_rehash']} stored results rehashed"
    )


if __name__ == "__main__":
    main()
