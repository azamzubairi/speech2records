"""Command line entry points.

`try` and `selftest` are the authoring loop: iterating on a domain by speaking
into a microphone is far too slow, so both run from text. `doctor` exists
because this project has already lost a session to an environment fault whose
visible symptom had nothing to do with its cause.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from s2r.config import Settings, SettingsError, load_settings
from s2r.prompts import PromptError, load_prompts
from s2r.render import describe
from s2r.schema import Domain, DomainError, load_domain

if TYPE_CHECKING:
    from s2r.clarification import Turn
    from s2r.state import Session

log = logging.getLogger("s2r")


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        level=logging.DEBUG if verbose else logging.INFO,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _load(settings: Settings) -> Domain:
    try:
        return load_domain(settings.paths.schema_file)
    except DomainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


def cmd_doctor(settings: Settings, _args: argparse.Namespace) -> int:
    checks: list[tuple[str, bool, str]] = []

    try:
        domain = load_domain(settings.paths.schema_file)
        checks.append(
            (
                "domain",
                True,
                f"{domain.name} v{domain.version}, "
                f"{len(domain.record_types)} record types",
            )
        )
    except DomainError as exc:
        domain = None
        checks.append(("domain", False, str(exc)))

    import httpx

    tags: set[str] = set()
    try:
        response = httpx.get(
            f"{settings.llm.base_url}/api/tags", timeout=settings.llm.health_timeout_s
        )
        response.raise_for_status()
        tags = {m["name"] for m in response.json().get("models", [])}
        checks.append(("ollama", True, f"reachable, {len(tags)} models"))
    except Exception as exc:
        checks.append(
            (
                "ollama",
                False,
                f"unreachable at {settings.llm.base_url} ({exc}). "
                "Start it with: ollama serve",
            )
        )

    if tags:
        present = settings.llm.model in tags
        checks.append(
            (
                "model",
                present,
                f"{settings.llm.model} present"
                if present
                else f"{settings.llm.model} NOT pulled. "
                f"Run: ollama pull {settings.llm.model}",
            )
        )

        # Residency is the difference between a turn that answers in under a
        # second and one that waits half a minute for the weights, so it is
        # worth reporting rather than leaving the speaker to guess.
        resident = False
        try:
            response = httpx.get(
                f"{settings.ollama_native_url}/api/ps",
                timeout=settings.llm.health_timeout_s,
            )
            response.raise_for_status()
            loaded = {m["name"] for m in response.json().get("models", [])}
            resident = settings.llm.model in loaded
        except Exception:
            pass  # a probe, not a dependency: unknown reads as not resident
        # Reported as passing either way: an unloaded model is a slow first
        # turn, not a broken environment, and `doctor`'s exit code is used in
        # scripts to mean "this machine can run the pipeline".
        checks.append(
            (
                "model resident",
                True,
                f"loaded, held for {settings.llm.keep_alive} after each request"
                if resident
                else "not loaded; the next request pays a full model load "
                "(`s2r ui` preloads it)",
            )
        )

    try:
        import faster_whisper  # noqa: F401

        checks.append(("faster-whisper", True, "importable"))
    except ImportError as exc:
        checks.append(("faster-whisper", False, str(exc)))

    cache = Path.home() / ".cache" / "huggingface" / "hub"
    cached = list(cache.glob(f"*{settings.whisper.model}*")) if cache.is_dir() else []
    # Passing either way, like "model resident": on a fresh install the model is
    # downloaded by the first transcription, which is expected, not a fault.
    checks.append(
        (
            "whisper model",
            True,
            f"{settings.whisper.model} cached"
            if cached
            else f"{settings.whisper.model} not downloaded yet; "
            "the first transcription fetches it (~1.5 GB)",
        )
    )

    try:
        import numpy  # noqa: F401

        checks.append(("numpy", True, "importable"))
    except ImportError as exc:
        checks.append(("numpy", False, str(exc)))

    try:
        import gradio  # noqa: F401

        checks.append(("gradio", True, "importable (UI available)"))
    except ImportError:
        checks.append(
            (
                "gradio",
                False,
                "not installed; UI unavailable. Run: uv sync --extra ui",
            )
        )

    if domain is not None:
        try:
            prompts = load_prompts(settings, domain)
            checks.append(
                (
                    "prompts",
                    True,
                    f"{len(prompts.template_names)} templates, "
                    f"messages for '{domain.language}'",
                )
            )
        except PromptError as exc:
            checks.append(("prompts", False, str(exc)))

    width = max(len(name) for name, _, _ in checks)
    failed = 0
    for name, ok, detail in checks:
        mark = "OK  " if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"[{mark}] {name.ljust(width)}  {detail}")

    print()
    for key, value in settings.describe().items():
        print(f"    {key} = {value}")

    if domain is not None:
        provisional = domain.provisional_fields()
        if provisional:
            print()
            print(f"    {len(provisional)} provisional declaration(s) — see `validate`")

    return 1 if failed else 0


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


def cmd_validate(settings: Settings, args: argparse.Namespace) -> int:
    domain = _load(settings)
    print(f"{domain.name} v{domain.version} ({domain.language})")
    try:
        prompts = load_prompts(settings, domain)
        print(
            f"  prompts: {len(prompts.template_names)} templates, "
            f"messages for '{domain.language}'"
        )
    except PromptError as exc:
        print(f"  PROBLEM  {exc}")
        return 1
    print(
        f"  {len(domain.record_types)} record types, "
        f"{len(domain.master_data)} master-data tables, "
        f"{len(domain.vocabulary)} vocabulary terms"
    )

    problems = 0
    warnings = 0

    for record_type in domain.record_types:
        required = record_type.required_field_names()
        print(f"\n  {record_type.id} ({record_type.label})")
        print(f"    {len(record_type.all_fields)} fields, {len(required)} required")
        for group in record_type.require_one_of:
            print(f"    one of: {', '.join(group.fields)}")

        if len(record_type.routing_examples) < 3:
            print(
                f"    WARN  only {len(record_type.routing_examples)} routing "
                "example(s); 3+ makes selftest meaningful"
            )
            warnings += 1

        for decl in record_type.all_fields:
            if decl.required and not decl.clarify:
                print(
                    f"    WARN  required field '{decl.name}' has no `clarify` question;"
                    " a generated one will be used"
                )
                warnings += 1
            if decl.type == "quantity" and not decl.unit and not decl.units:
                print(f"    WARN  quantity field '{decl.name}' declares no unit")
                warnings += 1
            if decl.provisional:
                mark = "FAIL" if args.strict else "TODO"
                print(
                    f"    {mark}  '{decl.name}' is provisional — "
                    "confirm with the domain source"
                )
                if args.strict:
                    problems += 1

    # Discriminability. Near-identical descriptions are the usual cause of
    # routing failure, and nothing else in the pipeline will tell you.
    print("\n  description overlap:")
    descriptions = {
        rt.id: set(rt.description.lower().split()) for rt in domain.record_types
    }
    ids = list(descriptions)
    for i, left in enumerate(ids):
        for right in ids[i + 1 :]:
            a, b = descriptions[left], descriptions[right]
            overlap = len(a & b) / max(len(a | b), 1)
            if overlap > 0.5:
                print(f"    WARN  {left} vs {right}: {overlap:.0%} word overlap")
                warnings += 1

    print(f"\n{problems} problem(s), {warnings} warning(s)")
    return 1 if problems else 0


# ---------------------------------------------------------------------------
# try / selftest
# ---------------------------------------------------------------------------


def _yes_no(session: Session) -> tuple[str, str]:
    """The schema language's words for a yes/no value."""
    return (
        session.prompts.message("value.affirmed"),
        session.prompts.message("value.denied"),
    )


def _render(turn: Turn, yes_no: tuple[str, str], indent: str = "  ") -> None:
    if turn.record_type is not None:
        print(f"{indent}record type : {turn.record_type.id}")
    for label, text in describe(
        turn.values,
        turn.items,
        item_label=lambda i: f"item {i}",
        record_type=turn.record_type,
        yes_no=yes_no,
    ):
        print(f"{indent}  {label} = {text}")
    for error in turn.errors:
        print(f"{indent}  ERROR {error}")
    if turn.kind == "choose":
        print(f"{indent}UNDECIDED   : {turn.message}")
        for option in turn.options:
            mark = "*" if option.suggested else "-"
            print(f"{indent}  {mark} {option.record_type_id}: {option.label}")
    elif turn.kind == "question":
        print(f"{indent}MISSING     : {', '.join(turn.pending_fields)}")
        print(f"{indent}{turn.prompt_text()}")
    elif turn.kind == "confirm":
        print(f"{indent}READY TO WRITE (awaiting confirmation)")
    elif turn.kind == "failed":
        print(f"{indent}FAILED      : {turn.message}")


async def _run_try(settings: Settings, args: argparse.Namespace) -> int:
    from s2r.persistence import Database
    from s2r.state import Session

    domain = _load(settings)
    # Opened even without --write: names are matched against the master data
    # in it. Nothing is written unless the record is confirmed.
    session = Session(
        settings,
        domain,
        load_prompts(settings, domain),
        database=Database(settings.database_path, domain),
    )

    if args.interactive:
        return await _converse(session, args.text)
    if not args.text:
        print("error: give an utterance, or use --interactive", file=sys.stderr)
        return 2

    print(f"> {args.text}")
    turn = await session.submit(args.text)
    _render(turn, _yes_no(session))

    for followup in args.followup or []:
        if turn.kind not in ("question", "choose"):
            break
        print(f"\n> {followup}")
        turn = await session.submit(followup)
        _render(turn, _yes_no(session))

    if turn.kind == "confirm" and args.write:
        written = session.confirm()
        print(f"\n  {written.message}")
    return 0


def _ask(prompt: str) -> str | None:
    """One line from the terminal, or None when the user has left."""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


async def _converse(session: Session, first: str | None) -> int:
    """The UI's conversation, typed: one record after another until EOF.

    Answers go to the same session, so a reply continues the record in progress
    exactly as a spoken one does. A blank answer discards the draft, like the
    UI's discard button; a blank line with no draft in progress ends the run.
    """
    utterance = first
    while True:
        if not utterance:
            utterance = _ask("\n> ")
            if not utterance:
                return 0
        turn = await session.submit(utterance)
        _render(turn, _yes_no(session))
        utterance = None

        while turn.kind in ("question", "choose"):
            answer = _ask("> ")
            if answer is None:
                return 0
            if not answer:
                break
            turn = await session.submit(answer)
            _render(turn, _yes_no(session))

        if turn.kind == "confirm" and (_ask("  write? [y/N] ") or "").lower() == "y":
            print(f"  {session.confirm().message}")
        elif turn.kind in ("question", "choose", "confirm"):
            print("  discarded")
        session.reset()


async def _run_selftest(settings: Settings, args: argparse.Namespace) -> int:
    """Route every declared routing_example and report accuracy.

    The examples are already labelled data, so a domain carries its own
    regression suite. This is the same harness the routing evaluation uses.
    """
    from s2r.routing import Router

    domain = _load(settings)
    router = Router(settings, domain, load_prompts(settings, domain))

    total = 0
    correct = 0
    failures: list[tuple[str, str, str, float]] = []

    for record_type in domain.record_types:
        for example in record_type.routing_examples:
            total += 1
            result = await router.route(example)
            got = result.record_type.id if result.record_type else router.abstain
            if got == record_type.id:
                correct += 1
            else:
                failures.append((example, record_type.id, got, result.confidence))
            if args.verbose:
                mark = "ok " if got == record_type.id else "MISS"
                print(f"  [{mark}] {record_type.id:16} <- {example}")

    print(f"\nrouting: {correct}/{total} correct", end="")
    print(f" ({correct / total:.1%})" if total else "")
    for example, expected, got, confidence in failures:
        print(f"\n  expected {expected}, got {got} (conf {confidence:.2f})")
        print(f"    {example}")
    return 0 if correct == total else 1


# ---------------------------------------------------------------------------
# records / ui
# ---------------------------------------------------------------------------


def cmd_records(settings: Settings, args: argparse.Namespace) -> int:
    from s2r.persistence import Database

    domain = _load(settings)
    database = Database(settings.database_path, domain)
    for record_type in domain.record_types:
        rows = database.fetch_all(record_type)
        if not rows and not args.all:
            continue
        print(f"\n{record_type.id}: {len(rows)} row(s)")
        for row in rows[: args.limit]:
            visible = {
                k: v for k, v in row.items() if v is not None and not k.startswith("_")
            }
            print(f"  {json.dumps(visible, ensure_ascii=False, default=str)}")
    return 0


def cmd_gold(settings: Settings, args: argparse.Namespace) -> int:
    """Check the annotations against the schema, and describe the corpus.

    Run while annotating, not after. A field name that the schema does not
    declare scores as a miss and looks exactly like a model failure, so it has
    to be caught by the person who can still remember what they meant.
    """
    from s2r.eval import GoldError, dataset_version, load_gold, validate_gold

    domain = _load(settings)
    root = Path(args.dir) if args.dir else settings.paths.gold_dir
    try:
        files = load_gold(root, split=args.split)
    except GoldError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not files:
        where = f"{root}" + (f" (split {args.split})" if args.split else "")
        print(f"No annotation files under {where}.")
        return 0

    problems = validate_gold(files, domain)
    items = [item for gold in files for item in gold.utterances]

    print(f"{len(files)} file(s), {len(items)} utterance(s)")
    print(f"dataset version: {dataset_version(root)}")
    print()

    by_split: dict[str, int] = {}
    for gold in files:
        by_split[gold.meta.split] = by_split.get(gold.meta.split, 0) + len(
            gold.utterances
        )
    for split, count in sorted(by_split.items()):
        print(f"  {split:<6} {count:>4}")
    print()

    width = max((len(rt.id) for rt in domain.record_types), default=10)
    for record_type in domain.record_types:
        matching = [i for i in items if i.record_type == record_type.id]
        under = sum(1 for i in matching if i.omitted)
        print(
            f"  {record_type.id.ljust(width)}  {len(matching):>4}  "
            f"({under} under-specified)"
        )
    out_of_domain = sum(1 for i in items if i.record_type is None)
    print(f"  {'(none of these)'.ljust(width)}  {out_of_domain:>4}")
    print()

    # These two counts are what E2's abstention question and E4 rest on, and
    # both are recording-session decisions that cannot be repaired afterwards.
    if not out_of_domain:
        print(
            "  WARN  no out-of-domain utterances: whether the system abstains "
            "rather than guesses cannot be measured"
        )
    if not any(i.omitted for i in items):
        print(
            "  WARN  no under-specified utterances: the clarification ablation "
            "has nothing to compare and will report no difference"
        )

    for problem in problems:
        print(f"  FAIL  {problem}")
    print(f"\n{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_ui(settings: Settings, _args: argparse.Namespace) -> int:
    try:
        from s2r.ui import launch
    except ImportError as exc:
        print(
            f"error: the UI needs gradio ({exc}).\n"
            '       Run: uv pip install -e ".[ui]"',
            file=sys.stderr,
        )
        return 2
    launch(settings)
    return 0


def cmd_captures(settings: Settings, _args: argparse.Namespace) -> int:
    from s2r.capture import CaptureStore

    store = CaptureStore(settings.paths.data_dir)
    captures = store.load_all()
    print(f"{len(captures)} capture(s) in {store.index_path}")
    for capture in captures:
        print(
            f"  {capture.id}  {capture.duration_s:5.1f}s  {capture.turn:13} "
            f"{(capture.transcript or '(not transcribed)')[:70]}"
        )
    return 0


# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="s2r", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--settings", help="Settings file (default: config/settings.yaml)"
    )
    parser.add_argument("--schema", help="Schema file (overrides paths.schema_file)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check that the environment is ready")
    p_validate = sub.add_parser(
        "validate", help="Validate the schema and report weak declarations"
    )
    p_validate.add_argument(
        "--strict",
        action="store_true",
        help="Fail on provisional declarations (use before an evaluation run)",
    )

    p_try = sub.add_parser("try", help="Run text through the pipeline (no audio)")
    p_try.add_argument("text", nargs="?")
    p_try.add_argument(
        "--followup", action="append", help="Clarification answer; repeatable"
    )
    p_try.add_argument("--write", action="store_true", help="Confirm and write the row")
    p_try.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Answer questions as they are asked, then confirm; blank line discards",
    )

    p_self = sub.add_parser(
        "selftest", help="Route every declared routing_example and report accuracy"
    )
    p_self.add_argument("-v", "--verbose", action="store_true", dest="verbose")

    p_records = sub.add_parser("records", help="Show stored records")
    p_records.add_argument("--limit", type=int, default=20)
    p_records.add_argument("--all", action="store_true", help="Include empty tables")

    sub.add_parser("captures", help="List captured audio and transcripts")

    p_gold = sub.add_parser(
        "gold", help="Validate gold annotations and report corpus statistics"
    )
    p_gold.add_argument(
        "--split", choices=["dev", "test"], help="Only this split (default: all)"
    )
    p_gold.add_argument("--dir", help="Annotation directory (overrides paths.gold_dir)")

    sub.add_parser("ui", help="Launch the recording interface")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _configure_logging(getattr(args, "verbose", False))

    try:
        settings = load_settings(Path(args.settings) if args.settings else None)
    except SettingsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.schema:
        settings.paths.schema_file = Path(args.schema)

    if args.command == "doctor":
        return cmd_doctor(settings, args)
    if args.command == "validate":
        return cmd_validate(settings, args)
    if args.command == "try":
        return asyncio.run(_run_try(settings, args))
    if args.command == "selftest":
        return asyncio.run(_run_selftest(settings, args))
    if args.command == "records":
        return cmd_records(settings, args)
    if args.command == "captures":
        return cmd_captures(settings, args)
    if args.command == "gold":
        return cmd_gold(settings, args)
    if args.command == "ui":
        return cmd_ui(settings, args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
